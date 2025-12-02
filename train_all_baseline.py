"""Script to train all 5 object models using the baseline SphereNet."""
import subprocess
import sys

# List of all objects to train
objects = ['dog', 'hand', 'pot', 'rod', 'sofa']

# Training parameters
num_spheres = 256
num_epochs = 256
learning_rate = 0.0005
use_additional_losses = True

print("=" * 60)
print("Training all 5 objects with baseline SphereNet")
print("=" * 60)
print(f"Configuration:")
print(f"  Number of spheres: {num_spheres}")
print(f"  Epochs: {num_epochs}")
print(f"  Learning rate: {learning_rate}")
print(f"  Additional losses: {use_additional_losses}")
print("=" * 60)
print()

for i, obj in enumerate(objects, 1):
    print(f"\n{'=' * 60}")
    print(f"Training {i}/{len(objects)}: {obj.upper()}")
    print(f"{'=' * 60}\n")
    
    # Build command
    cmd = [
        sys.executable,  # Use the same Python interpreter
        "train_baseline.py",
        "--object", obj,
        "--num-spheres", str(num_spheres),
        "--num-epochs", str(num_epochs),
        "--learning-rate", str(learning_rate)
    ]
    
    # Add additional losses flag if enabled
    if use_additional_losses:
        cmd.append("--use-additional-losses")
    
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

print("\n" + "=" * 60)
print("All training complete!")
print("=" * 60)
print("\nModels saved in ./baseline_output/")
