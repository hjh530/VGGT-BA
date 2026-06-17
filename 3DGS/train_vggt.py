"""VGGT-BA enhanced 3DGS training with optional MCMC + Camera Pose Optimization.

Modes (via --mode):
  vanilla   : Original 3DGS training
  mcmc      : 3DGS + MCMC density control
  pose_opt  : 3DGS + Camera pose optimization
  mcmc_pose : 3DGS + MCMC + Camera pose optimization
"""
import os, sys, copy, math
import torch
from random import randint
import numpy as np
from tqdm import tqdm
from argparse import ArgumentParser, Namespace

# Add original 3DGS to path
_gs_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_gs_dir, "gaussian-splatting"))

from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from utils.image_utils import psnr

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
except:
    FUSED_SSIM_AVAILABLE = False

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False

# Our modules
sys.path.insert(0, os.path.join(_gs_dir, "modules"))
from camera_opt import CameraOptModule
from mcmc import MCMCController


def training(dataset, opt, pipe, testing_iterations, saving_iterations,
             checkpoint_iterations, checkpoint, debug_from, args):

    mode = args.mode
    use_mcmc = mode in ("mcmc", "mcmc_pose")
    use_pose_opt = mode in ("pose_opt", "mcmc_pose")

    print(f"Mode: {mode} | MCMC={'ON' if use_mcmc else 'OFF'} | PoseOpt={'ON' if use_pose_opt else 'OFF'}")

    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)

    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    use_sparse_adam = opt.optimizer_type == "sparse_adam" and SPARSE_ADAM_AVAILABLE

    # ── Camera Pose Optimization Setup ──
    camera_opt = None
    pose_optimizer = None
    if use_pose_opt:
        n_cameras = len(scene.getTrainCameras()) + len(scene.getTestCameras())
        camera_opt = CameraOptModule(n_cameras).cuda()
        camera_opt.zero_init()
        pose_optimizer = torch.optim.Adam(
            camera_opt.parameters(),
            lr=args.pose_opt_lr,
            weight_decay=getattr(args, 'pose_opt_reg', 0.0),
        )

    # ── MCMC Controller ──
    mcmc = None
    if use_mcmc:
        mcmc = MCMCController(
            cap_max=getattr(args, 'mcmc_cap_max', 1_000_000),
            noise_lr=getattr(args, 'mcmc_noise_lr', 5e5),
            refine_start_iter=500,
            refine_stop_iter=getattr(args, 'mcmc_refine_stop', 25_000),
            refine_every=100,
            min_opacity=0.005,
            verbose=True,
        )

    viewpoint_stack = scene.getTrainCameras().copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))
    ema_loss_for_log = 0.0

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training")
    first_iter += 1

    for iteration in range(first_iter, opt.iterations + 1):
        iter_start.record()

        gaussians.update_learning_rate(iteration)

        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_indices = list(range(len(viewpoint_stack)))
        rand_idx = randint(0, len(viewpoint_indices) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)
        vind = viewpoint_indices.pop(rand_idx)

        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background

        # ── Apply pose optimization ──
        if camera_opt is not None:
            w2c = viewpoint_cam.world_view_transform.T  # (4,4)
            c2w = torch.linalg.inv(w2c)
            cam_id = torch.tensor([vind], device="cuda")
            c2w_corrected = camera_opt(c2w.unsqueeze(0), cam_id).squeeze(0)

            # Override camera pose for rendering
            # Save original and replace
            orig_wvt = viewpoint_cam.world_view_transform
            orig_full_proj = viewpoint_cam.full_proj_transform
            orig_camera_center = viewpoint_cam.camera_center

            viewpoint_cam.world_view_transform = torch.linalg.inv(c2w_corrected).T.contiguous()
            # Recompute projection: projmat = K @ w2c = K @ world_view_transform
            if hasattr(viewpoint_cam, 'projection_matrix'):
                viewpoint_cam.full_proj_transform = (
                    viewpoint_cam.projection_matrix @ viewpoint_cam.world_view_transform
                ).contiguous()
            viewpoint_cam.camera_center = c2w_corrected[:3, 3]

        # ── Render ──
        render_pkg = render(
            viewpoint_cam, gaussians, pipe, bg,
            use_trained_exp=dataset.train_test_exp,
            separate_sh=SPARSE_ADAM_AVAILABLE
        )
        image = render_pkg["render"]
        viewspace_point_tensor = render_pkg["viewspace_points"]
        visibility_filter = render_pkg["visibility_filter"]
        radii = render_pkg["radii"]

        if viewpoint_cam.alpha_mask is not None:
            image = image * viewpoint_cam.alpha_mask.cuda()

        # ── Restore original pose ──
        if camera_opt is not None:
            viewpoint_cam.world_view_transform = orig_wvt
            viewpoint_cam.full_proj_transform = orig_full_proj
            viewpoint_cam.camera_center = orig_camera_center

        # ── Loss ──
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        if FUSED_SSIM_AVAILABLE:
            ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        else:
            ssim_value = ssim(image, gt_image)

        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)

        loss.backward()

        iter_end.record()

        with torch.no_grad():
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log

            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.7f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            training_report(tb_writer, iteration, Ll1, loss, l1_loss,
                          iter_start.elapsed_time(iter_end), testing_iterations,
                          scene, render,
                          (pipe, background, 1., SPARSE_ADAM_AVAILABLE, None, dataset.train_test_exp),
                          dataset.train_test_exp)

            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)

            # ── Density Control ──
            if use_mcmc:
                # MCMC handles density AFTER optimizer step
                pass  # moved to post-optimizer section
            else:
                # Original 3DGS densification
                if iteration < opt.densify_until_iter:
                    gaussians.max_radii2D[visibility_filter] = torch.max(
                        gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                    if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                        size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                        gaussians.densify_and_prune(
                            opt.densify_grad_threshold, 0.005,
                            scene.cameras_extent, size_threshold, radii)

                    if iteration % opt.opacity_reset_interval == 0 or \
                       (dataset.white_background and iteration == opt.densify_from_iter):
                        gaussians.reset_opacity()

            # ── Optimizer step ──
            if iteration < opt.iterations:
                # Step Gaussians optimizer
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none=True)
                if use_sparse_adam:
                    visible = radii > 0
                    gaussians.optimizer.step(visible, radii.shape[0])
                    gaussians.optimizer.zero_grad(set_to_none=True)
                else:
                    gaussians.optimizer.step()
                    gaussians.optimizer.zero_grad(set_to_none=True)

                # Step pose optimizer
                if pose_optimizer is not None:
                    pose_optimizer.step()
                    pose_optimizer.zero_grad(set_to_none=True)

            # ── MCMC post-optimizer step ──
            if use_mcmc and mcmc is not None:
                params = {
                    "means": gaussians._xyz,
                    "scales": gaussians._scaling,
                    "quats": gaussians._rotation,
                    "opacities": gaussians._opacity,
                }
                optimizers = {
                    "means": gaussians.optimizer,
                    "scales": gaussians.optimizer,
                    "quats": gaussians.optimizer,
                    "opacities": gaussians.optimizer,
                }
                xyz_lr = gaussians.optimizer.param_groups[0]["lr"]
                mcmc.step_post_backward(params, optimizers, iteration, xyz_lr)

            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving Checkpoint")
                torch.save((gaussians.capture(), iteration),
                          scene.model_path + "/chkpnt" + str(iteration) + ".pth")

    # ── Save optimized poses ──
    if camera_opt is not None:
        save_optimized_poses(scene, camera_opt, dataset.model_path)


def save_optimized_poses(scene, camera_opt, output_dir):
    """Extract BA-initial + optimized delta → final poses, save as COLMAP .bin."""
    import utils.colmap as colmap_utils

    all_cameras = scene.getTrainCameras() + scene.getTestCameras()
    c2w_initial = torch.stack([
        torch.linalg.inv(torch.tensor(c.world_view_transform.T, device="cuda"))
        for c in all_cameras
    ])

    with torch.no_grad():
        ids = torch.arange(len(all_cameras), device="cuda")
        c2w_opt = camera_opt(c2w_initial, ids)

    c2w_opt = c2w_opt.cpu().numpy()

    # Write as COLMAP images.bin
    import numpy as np
    images_out = {}
    for i, cam in enumerate(all_cameras):
        R = c2w_opt[i, :3, :3].astype(np.float64)
        t = c2w_opt[i, :3, 3].astype(np.float64)
        qvec = colmap_utils.rotmat2qvec(R)
        # Get camera id from scene
        cam_id = getattr(cam, 'camera_id', 1)
        images_out[i + 1] = colmap_utils.Image(
            id=i + 1, qvec=qvec, tvec=t,
            camera_id=cam_id,
            name=getattr(cam, 'image_name', f'{i:04d}'),
            xys=np.zeros((0, 2), dtype=np.float64),
            point3D_ids=np.zeros(0, dtype=np.int64),
        )

    colmap_utils.write_images_binary(images_out, os.path.join(output_dir, 'images_opt.bin'))
    print(f"Saved optimized poses to {output_dir}/images_opt.bin ({len(images_out)} cameras)")


def prepare_output_and_logger(args):
    if not args.model_path:
        import uuid
        args.model_path = os.path.join("./output/", str(uuid.uuid4())[0:10])
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as f:
        f.write(str(Namespace(**vars(args))))
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    return tb_writer


def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed,
                    testing_iterations, scene, renderFunc, renderArgs, train_test_exp):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = (
            {'name': 'test', 'cameras': scene.getTestCameras()},
            {'name': 'train',
             'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())]
                        for idx in range(5, 30, 5)]}
        )
        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for viewpoint in config['cameras']:
                    img = torch.clamp(
                        renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"],
                        0.0, 1.0)
                    gt = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if train_test_exp:
                        img = img[..., img.shape[-1] // 2:]
                        gt = gt[..., gt.shape[-1] // 2:]
                    if tb_writer:
                        pass  # skip image logging for brevity
                    l1_test += l1_loss(img, gt).mean().double()
                    psnr_test += psnr(img, gt).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                print(f"\n[ITER {iteration}] {config['name']}: L1 {l1_test:.4f} PSNR {psnr_test:.2f}")
                if tb_writer:
                    tb_writer.add_scalar(f"{config['name']}/l1_loss", l1_test, iteration)
                    tb_writer.add_scalar(f"{config['name']}/psnr", psnr_test, iteration)

        if tb_writer:
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = ArgumentParser(description="VGGT-BA 3DGS Training")

    # Original 3DGS args
    from arguments import ModelParams, PipelineParams, OptimizationParams
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)

    # Our args
    parser.add_argument("--mode", type=str, default="vanilla",
                        choices=["vanilla", "mcmc", "pose_opt", "mcmc_pose"],
                        help="Training mode")
    parser.add_argument("--pose_opt_lr", type=float, default=1e-5,
                        help="Learning rate for camera pose optimization")
    parser.add_argument("--pose_opt_reg", type=float, default=0.0,
                        help="Weight decay for pose optimizer")
    parser.add_argument("--mcmc_cap_max", type=int, default=1_000_000)
    parser.add_argument("--mcmc_noise_lr", type=float, default=5e5)
    parser.add_argument("--mcmc_refine_stop", type=int, default=25_000)

    # Standard 3DGS args
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)

    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)

    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(
        lp.extract(args), op.extract(args), pp.extract(args),
        args.test_iterations, args.save_iterations,
        args.checkpoint_iterations, args.start_checkpoint,
        args.debug_from, args
    )
    print("\nTraining complete.")
