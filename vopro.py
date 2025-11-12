import numpy as np
import matplotlib.pyplot as plt
import os

print("Generating plots...")

# Load trajectory
trajectory = np.loadtxt('trajectory_00.txt')

# Plot 1: Trajectory
plt.figure(figsize=(10, 8))
plt.plot(trajectory[:, 0], trajectory[:, 2], 'r-', linewidth=2)
plt.plot(trajectory[0, 0], trajectory[0, 2], 'go', markersize=12, label='Start')
plt.plot(trajectory[-1, 0], trajectory[-1, 2], 'rs', markersize=12, label='End')
plt.xlabel('X (meters)')
plt.ylabel('Z (meters)')
plt.title('VO Trajectory - KITTI Sequence 00')
plt.legend()
plt.grid(True, alpha=0.3)
plt.axis('equal')
plt.savefig('trajectory_00.png', dpi=150)
print("✓ Saved: trajectory_00.png")
plt.close()

# Try to plot with ground truth
try:
    gt_poses = []
    with open('/home/nikhitha/Desktop/dataset/poses/00.txt', 'r') as f:
        for line in f:
            T = np.fromstring(line, dtype=float, sep=' ').reshape(3, 4)
            gt_poses.append(T)
    
    gt_traj = np.array([T[:, 3] for T in gt_poses])
    min_len = min(len(trajectory), len(gt_traj))
    
    # Comparison plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    axes[0].plot(gt_traj[:min_len, 0], gt_traj[:min_len, 2], 'b-', linewidth=2, label='Ground Truth')
    axes[0].plot(trajectory[:min_len, 0], trajectory[:min_len, 2], 'r--', linewidth=2, label='Estimated')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].axis('equal')
    
    errors = np.sqrt(np.sum((trajectory[:min_len] - gt_traj[:min_len])**2, axis=1))
    axes[1].plot(errors, linewidth=2, color='red')
    axes[1].set_xlabel('Frame Number')
    axes[1].set_ylabel('Error (meters)')
    
    plt.savefig('trajectory_00_comparison.png', dpi=150)
    print("✓ Saved: trajectory_00_comparison.png")
    plt.close()
    
    print("✓ Done!")
except:
    print("(Ground truth not available, but trajectory plot created)")
