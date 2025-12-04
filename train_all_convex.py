"""Script to train all 5 object models using the ConvexNet model."""

import subprocess
import sys
import argparse
from utils.defaults import (DOG, HAND, POT, ROD, SOFA,
                            NUM_CONVEXES, PLANES_PER_CONVEX, NUM_ITERATIONS, 
                            BATCH_SIZE, LEARNING_RATE)


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Train ConvexNet models for all shapes')
    
    parser.add_argument('--num-convexes', type=int, default=NUM_CONVEXES,
                        help=f'Number of convex primitives (default: {NUM_CONVEXES})')
    parser.add_argument('--num-planes', type=int, default=PLANES_PER_CONVEX,
                        help=f'Number of planes per convex (default: {PLANES_PER_CONVEX})')
    parser.add_argument('--num-iterations', type=int, default=NUM_ITERATIONS,
                        help=f'Number of training iterations (default: {NUM_ITERATIONS})')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE,
                        help=f'Batch size (default: {BATCH_SIZE})')
    parser.add_argument('--learning-rate', type=float, default=LEARNING_RATE,
                        help=f'Learning rate (default: {LEARNING_RATE})')
    parser.add_argument('--device', type=str, default=None,
                        choices=['cuda', 'cpu'],
                        help='Device to use (default: auto-detect)')
    parser.add_argument('--plot', action='store_true',
                        help='Plot training losses for each model')
    
    args = parser.parse_args()
    
    # List of all objects to train
    objects = [DOG, HAND, POT, ROD, SOFA]
    
    print("=" * 70)
    print("Training all 5 objects with ConvexNet")
    print("=" * 70)
    print("Configuration:")
    print(f"  Number of convexes: {args.num_convexes}")
    print(f"  Planes per convex: {args.num_planes}")
    print(f"  Iterations: {args.num_iterations}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.learning_rate}")
    if args.device:
        print(f"  Device: {args.device}")
    else:
        print(f"  Device: auto-detect")
    print(f"  Plot losses: {args.plot}")
    print("=" * 70)
    print()
    
    for i, obj in enumerate(objects, 1):
        print(f"\n{'=' * 70}")
        print(f"Training {i}/{len(objects)}: {obj.upper()}")
        print(f"{'=' * 70}\n")
        
        # Build command
        cmd = [
            sys.executable,  # Use the same Python interpreter
            "train_convex.py",
            "--object", obj,
            "--num-convexes", str(args.num_convexes),
            "--planes-per-convex", str(args.num_planes),
            "--num-iterations", str(args.num_iterations),
            "--batch-size", str(args.batch_size),
            "--learning-rate", str(args.learning_rate)
        ]
        
        # Add device if specified
        if args.device:
            cmd.extend(["--device", args.device])
        
        # Add plot flag if enabled
        if args.plot:
            cmd.append("--plot")
        
        # Run training
        try:
            subprocess.run(cmd, check=True)
            print(f"\n✓ Successfully trained {obj}")
        except subprocess.CalledProcessError as e:
            print(f"\n✗ Error training {obj}: {e}")
            print("Continuing to next object...")
        except KeyboardInterrupt:
            print("\n\nTraining interrupted by user.")
            sys.exit(1)
    
    print("\n" + "=" * 70)
    print("All training complete!")
    print("=" * 70)
    print(f"\nModels saved in models/ with naming format:")
    print(f"  {{object}}/{args.num_convexes}_{args.num_planes}_{args.num_iterations}.pth")
    print(f"  {{object}}/{args.num_convexes}_{args.num_planes}_{args.num_iterations}_metrics.json")
    print("=" * 70)


if __name__ == "__main__":
    main()
