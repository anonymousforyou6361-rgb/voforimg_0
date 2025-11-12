import os
import numpy as np
import cv2
import argparse
from pathlib import Path


def align_trajectories(gt_traj, est_traj):
    centroid_gt = np.mean(gt_traj, axis=0)
    centroid_est = np.mean(est_traj, axis=0)
    gt_centered = gt_traj - centroid_gt
    est_centered = est_traj - centroid_est
    scale = np.linalg.norm(gt_centered) / np.linalg.norm(est_centered)
    est_aligned = est_centered * scale + centroid_gt
    return est_aligned

def parse_kitti_calib(calib_file):
    """Parse KITTI calibration file and extract K from P0 (left camera)"""
    with open(calib_file, 'r') as f:
        for line in f:
            if line.startswith('P0:'):
                P0 = np.array([float(x) for x in line.strip().split()[1:13]]).reshape(3, 4)
                K = P0[:3, :3]  # Extract intrinsic matrix
                return K
    raise ValueError("P0 not found in calibration file")

def load_poses_ground_truth(poses_file):
    """Load ground truth poses from KITTI format (3x4 matrices per line)"""
    poses = []
    with open(poses_file, 'r') as f:
        for line in f:
            T = np.fromstring(line, dtype=float, sep=' ').reshape(3, 4)
            T_full = np.vstack([T, [0, 0, 0, 1]])
            poses.append(T_full)
    return poses

def load_sequence_images(sequence_dir, pattern="*.png"):
    """Load all images from a KITTI sequence directory"""
    img_files = sorted(Path(sequence_dir).glob(pattern))
    images = []
    for f in img_files:
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            images.append(img)
    return images, [str(f) for f in img_files]

def detect_and_match(img1, img2, feature_count=3000):
    """Detect ORB features and match between two frames"""
    orb = cv2.ORB_create(nfeatures=feature_count)
    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)
    
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return None, None
    
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    
    # Keep top matches by descriptor distance
    matches = sorted(matches, key=lambda x: x.distance)
    keep = max(100, int(0.3 * len(matches)))
    matches = matches[:keep]
    
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    
    return pts1, pts2

def estimate_motion(pts1, pts2, K, ransac_thresh=1.0):
    """Estimate Essential matrix and recover pose with RANSAC"""
    E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, 
                                    prob=0.999, threshold=ransac_thresh)
    if E is None:
        return None, None, None
    
    mask = mask.ravel().astype(bool)
    pts1_inliers = pts1[mask]
    pts2_inliers = pts2[mask]
    
    if len(pts1_inliers) < 8:
        return None, None, None
    
    _, R, t, _ = cv2.recoverPose(E, pts1_inliers, pts2_inliers, K)
    return R, t, mask

def compose_transform(T_prev, R, t, scale=1.0):
    """Compose relative motion into global pose"""
    T_rel = np.eye(4)
    T_rel[:3, :3] = R
    T_rel[:3, 3] = (t * scale).ravel()
    return T_prev @ T_rel

def compute_absolute_trajectory_error(estimated_poses, gt_poses):
    """Compute ATE (RMSE of translation errors after alignment)"""
    # Simple metric: translation error per frame
    errors = []
    for est, gt in zip(estimated_poses, gt_poses):
        trans_err = np.linalg.norm(est[:3, 3] - gt[:3, 3])
        errors.append(trans_err)
    return np.mean(errors), np.sqrt(np.mean(np.square(errors)))

def run_vo_on_sequence(sequence_path, calib_path, gt_poses_path=None, 
                       output_file=None, feature_count=3000):
    """Run monocular VO on a KITTI sequence"""
    
    # Load calibration
    K = parse_kitti_calib(calib_path)
    print(f"Loaded intrinsics K:\n{K}")
    
    # Load images
    image_0_path = os.path.join(sequence_path, "image_0")
    images, img_files = load_sequence_images(image_0_path)
    print(f"Loaded {len(images)} images from {image_0_path}")
    
    if len(images) < 2:
        print("ERROR: Need at least 2 images")
        return
    
    # Load ground truth if available
    gt_poses = None
    if gt_poses_path and os.path.exists(gt_poses_path):
        gt_poses = load_poses_ground_truth(gt_poses_path)
        print(f"Loaded {len(gt_poses)} ground truth poses")
    
    # Initialize VO
    T_global = np.eye(4)
    estimated_poses = [T_global.copy()]
    
    # Statistics
    total_inliers = []
    failed_frames = []
    
    print("\nRunning Visual Odometry...")
    for i in range(len(images) - 1):
        pts1, pts2 = detect_and_match(images[i], images[i+1], feature_count)
        
        if pts1 is None:
            print(f"Frame {i:04d}->{i+1:04d}: insufficient matches")
            failed_frames.append(i)
            estimated_poses.append(T_global.copy())
            continue
        
        R, t, mask = estimate_motion(pts1, pts2, K)
        
        if R is None:
            print(f"Frame {i:04d}->{i+1:04d}: motion estimation failed")
            failed_frames.append(i)
            estimated_poses.append(T_global.copy())
            continue
        
        # Monocular scale is unknown; using unit norm (for relative trajectory shape)
        # For metric scale, you'd need stereo depth or ground truth alignment
        T_global = compose_transform(T_global, R, t, scale=1.0)
        estimated_poses.append(T_global.copy())
        
        inlier_count = int(mask.sum())
        total_inliers.append(inlier_count)
        
        if i % 50 == 0:
            print(f"Frame {i:04d}->{i+1:04d}: {inlier_count:4d} inliers, "
                  f"pos=[{T_global[0,3]:7.2f}, {T_global[1,3]:7.2f}, {T_global[2,3]:7.2f}]")
    
    print(f"\nCompleted {len(images)-1} frame pairs")
    print(f"Failed frames: {len(failed_frames)}")
    print(f"Average inliers: {np.mean(total_inliers):.1f}")
    
    # Save trajectory
    if output_file:
        traj_array = np.array([T[:3, 3] for T in estimated_poses])
        np.savetxt(output_file, traj_array, fmt='%.6f', 
                   header='x y z estimated trajectory')
        print(f"Saved trajectory to {output_file}")
    
    # Compare with ground truth if available
    if gt_poses and len(gt_poses) >= len(estimated_poses):
        mean_err, rmse = compute_absolute_trajectory_error(
            estimated_poses, gt_poses[:len(estimated_poses)])
        print(f"\nGround truth comparison:")
        print(f"  Mean translation error: {mean_err:.3f} m")
        print(f"  RMSE: {rmse:.3f} m")
        print(f"  Note: Monocular scale is arbitrary; errors reflect scale mismatch")
    
    return estimated_poses, gt_poses

def main():
    parser = argparse.ArgumentParser(description='KITTI Visual Odometry Runner')
    parser.add_argument('--dataset_root', type=str,
                        default='/home/nikhitha/Desktop/dataset',
                        help='Path to KITTI odometry dataset root (contains sequences/)')
    parser.add_argument('--sequence', type=str, default='00',
                        help='Sequence ID (00, 01, ..., 10)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output trajectory file (default: traj_<seq>.txt)')
    parser.add_argument('--features', type=int, default=3000,
                        help='Number of ORB features to detect')
    
    args = parser.parse_args()
    
    # Build paths
    sequence_path = os.path.join(args.dataset_root, 'sequences', args.sequence)
    calib_path = os.path.join(sequence_path, 'calib.txt')
    poses_path = os.path.join(args.dataset_root, 'poses', f'{args.sequence}.txt')
    
    if args.output is None:
        args.output = f'trajectory_{args.sequence}.txt'
    
    # Verify paths
    if not os.path.exists(sequence_path):
        print(f"ERROR: Sequence path not found: {sequence_path}")
        return
    if not os.path.exists(calib_path):
        print(f"ERROR: Calibration file not found: {calib_path}")
        return
    
    # Run VO
    run_vo_on_sequence(
        sequence_path=sequence_path,
        calib_path=calib_path,
        gt_poses_path=poses_path if os.path.exists(poses_path) else None,
        output_file=args.output,
        feature_count=args.features
    )

if __name__ == "__main__":
    main()
