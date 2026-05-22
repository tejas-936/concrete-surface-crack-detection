#!/usr/bin/env python3
import os
import argparse
import config

def parse_arguments():
    parser = argparse.ArgumentParser(description="Multi-Scale ResNet Pipeline for Concrete Surface Crack Severity Detection.")
    parser.add_argument('--stage', type=str, default='all', choices=['preprocess', 'train', 'evaluate', 'all'])
    parser.add_argument('--raw_pos', type=str, default=os.path.join(config.DATA_DIR, "Positive"))
    parser.add_argument('--raw_neg', type=str, default=os.path.join(config.DATA_DIR, "Negative"))
    parser.add_argument('--model_path', type=str, default=os.path.join(config.WORKING_DIR, 'best_model_phase2.keras'))
    return parser.parse_args()

def main():
    args = parse_arguments()
    config.init_seeds()

    if args.stage in ['preprocess', 'all']:
        from dataset_prep import prepare_dataset
        if os.path.exists(args.raw_neg) and os.path.exists(args.raw_pos):
            prepare_dataset(negative_dir=args.raw_neg, positive_dir=args.raw_pos)
        else:
            if args.stage == 'all':
                return

    if args.stage in ['train', 'all']:
        from train import run_training_pipeline
        if os.path.exists(config.SEVERITY_DIR) and os.listdir(config.SEVERITY_DIR):
            run_training_pipeline()

    if args.stage in ['evaluate', 'all']:
        from data_loader import get_generators
        from evaluate import run_evaluation
        if os.path.exists(args.model_path):
            _, val_generator = get_generators()
            run_evaluation(model_path=args.model_path, val_generator=val_generator)

if __name__ == "__main__":
    main()
