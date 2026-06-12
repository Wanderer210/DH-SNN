#!/usr/bin/env python3
"""Generate fixed test subset index files. Output is deterministic given seed and test_dir."""
import os, sys, json, argparse, hashlib, random
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_dir', type=str, required=True)
    parser.add_argument('--subset_size', type=int, required=True,
                        help='Number of samples (-1 = full test set)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out_json', type=str, required=True)
    args = parser.parse_args()

    test_dir = os.path.expanduser(args.test_dir)
    if not os.path.isdir(test_dir):
        print(f'ERROR: test_dir not found: {test_dir}')
        sys.exit(1)

    # List all .npy files sorted (ensures determinism)
    all_files = sorted([f for f in os.listdir(test_dir) if f.endswith('.npy')])
    total_samples = len(all_files)
    print(f'Test dir: {test_dir}')
    print(f'Total .npy files: {total_samples}')

    if args.subset_size == -1 or args.subset_size >= total_samples:
        subset_size = total_samples
        indices = list(range(total_samples))
    else:
        subset_size = args.subset_size
        # Deterministic selection using seed
        rng = random.Random(args.seed)
        indices = sorted(rng.sample(range(total_samples), subset_size))

    selected_filenames = [all_files[i] for i in indices]

    # Compute a hash of the subset for verification
    hash_input = f'{test_dir}|{args.seed}|{subset_size}|{",".join(map(str, indices))}'
    subset_hash = hashlib.md5(hash_input.encode()).hexdigest()

    result = {
        'test_dir': test_dir,
        'seed': args.seed,
        'subset_size': subset_size,
        'total_test_samples': total_samples,
        'selected_indices': indices,
        'selected_filenames': selected_filenames,
        'subset_hash': subset_hash,
    }

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, 'w') as f:
        json.dump(result, f, indent=2)
    print(f'Subset saved to {args.out_json}')
    print(f'  size={subset_size}, seed={args.seed}, hash={subset_hash[:12]}...')


if __name__ == '__main__':
    main()
