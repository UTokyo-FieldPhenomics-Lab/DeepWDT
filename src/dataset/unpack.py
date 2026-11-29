"""Prepare a DeepWDT dataset for training and evaluation.

Expected input layout (as distributed in bengaluru.zip / ginza_processed.zip):

    data/<dataset_name>/
        videos/            224 x 224 clips (.mp4 / .avi); a folder named videos_224/ is also accepted
        annotations.txt    one row per annotated frame (see README, "Annotation format")

Alternatively, already split files train.csv / val.csv / test.csv may be provided instead of
annotations.txt.

Output:

    data/<dataset_name>/
        train.csv, val.csv, test.csv          (written from annotations.txt if not present)
        rgb-images/Dancing/<clip>/00000.jpg   frames, 0-based, matching the 0-based frame_id
        labels/Dancing/<clip>/00000.txt       one "1 x0 y0 x1 y1" line per box
        check/<clip>_annotated.mp4            only with --check

Usage:
    python src/dataset/unpack.py --dataset bengaluru [--check]
"""

import argparse
import math
import os

import cv2
import pandas as pd

SPLITS = ('train', 'val', 'test')
COLUMNS = ['frame_id', 'run_id', 'dance_id', 'angle', 'x0', 'x1', 'y0', 'y1', 'video']


def parse_args():
    parser = argparse.ArgumentParser(description='Prepare a DeepWDT dataset')
    parser.add_argument('--dataset', type=str, required=True,
                        help='name of the dataset folder inside data/')
    parser.add_argument('--check', action='store_true',
                        help='also write videos with the annotations drawn on them, for visual checking')
    return parser.parse_args()


def dataset_dir(args):
    return os.path.join('data', args.dataset)


def videos_dir(args):
    for name in ('videos', 'videos_224'):
        path = os.path.join(dataset_dir(args), name)
        if os.path.isdir(path):
            return path
    raise FileNotFoundError(f'No videos/ folder found in {dataset_dir(args)}')


def split_annotations(args):
    """Write train/val/test.csv from a single annotations file, unless they already exist."""
    root = dataset_dir(args)
    if any(os.path.exists(os.path.join(root, f'{s}.csv')) for s in SPLITS):
        print('Split files found, using them as they are.')
        return

    for name in ('annotations.txt', 'annotations.csv'):
        path = os.path.join(root, name)
        if os.path.exists(path):
            break
    else:
        raise FileNotFoundError(f'Neither annotations.txt nor train/val/test.csv found in {root}')

    df = pd.read_csv(path, encoding='utf-8-sig')
    df = df.rename(columns={'filename': 'video', 'instance_id': 'dance_id'})
    if (df['frame_id'] < 0).any():
        raise ValueError(f'{path} contains negative frame IDs. This is the superseded Ginza annotation '
                         'file; please use ginza_processed.zip instead (see README, "Known issues").')
    df['frame_id'] = df['frame_id'].astype(int)

    for split in SPLITS:
        df_split = df[df['split'] == split]
        if len(df_split):
            df_split[COLUMNS].to_csv(os.path.join(root, f'{split}.csv'), index=False)
            print(f'{split}.csv: {df_split["video"].nunique()} clips, {len(df_split)} boxes')


def load_annotations(args):
    frames = [pd.read_csv(os.path.join(dataset_dir(args), f'{s}.csv'))
              for s in SPLITS if os.path.exists(os.path.join(dataset_dir(args), f'{s}.csv'))]
    return pd.concat(frames, ignore_index=True)


def unpack_frames(args):
    images_dir = os.path.join(dataset_dir(args), 'rgb-images', 'Dancing')
    os.makedirs(images_dir, exist_ok=True)
    source_dir = videos_dir(args)

    for video_filename in sorted(os.listdir(source_dir)):
        if not video_filename.lower().endswith(('.mp4', '.avi')):
            continue
        video_dir = os.path.join(images_dir, os.path.splitext(video_filename)[0])
        os.makedirs(video_dir, exist_ok=True)

        cap = cv2.VideoCapture(os.path.join(source_dir, video_filename))
        frame_index = 0  # 0-based, to match frame_id in the annotations
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            cv2.imwrite(os.path.join(video_dir, f'{frame_index:05d}.jpg'), frame)
            frame_index += 1
        cap.release()


def unpack_labels(args):
    df = load_annotations(args)
    labels_dir = os.path.join(dataset_dir(args), 'labels', 'Dancing')

    for video, video_df in df.groupby('video'):
        video_labels_dir = os.path.join(labels_dir, video)
        os.makedirs(video_labels_dir, exist_ok=True)

        for frame_id, frame_df in video_df.groupby('frame_id'):
            with open(os.path.join(video_labels_dir, f'{int(frame_id):05d}.txt'), 'w') as file:
                for _, row in frame_df.iterrows():
                    file.write(f"1 {row['x0']} {row['y0']} {row['x1']} {row['y1']}\n")


def check_videos(args):
    check_dir = os.path.join(dataset_dir(args), 'check')
    os.makedirs(check_dir, exist_ok=True)
    df = load_annotations(args)

    for video_name, video_df in df.groupby('video'):
        video_dir = os.path.join(dataset_dir(args), 'rgb-images', 'Dancing', video_name)
        if not os.path.isdir(video_dir):
            print(f'No video found for annotated clip {video_name}')
            continue
        frame_filenames = sorted(f for f in os.listdir(video_dir) if f.endswith('.jpg'))
        height, width = cv2.imread(os.path.join(video_dir, frame_filenames[0])).shape[:2]
        out = cv2.VideoWriter(os.path.join(check_dir, f'{video_name}_annotated.mp4'),
                              cv2.VideoWriter_fourcc(*'mp4v'), 30, (width, height))
        grouped = video_df.groupby('frame_id')

        for frame_filename in frame_filenames:
            frame_id = int(os.path.splitext(frame_filename)[0])
            frame = cv2.imread(os.path.join(video_dir, frame_filename))
            if frame_id in grouped.groups:
                for _, row in grouped.get_group(frame_id).iterrows():
                    x0, y0, x1, y1 = int(row['x0']), int(row['y0']), int(row['x1']), int(row['y1'])
                    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
                    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                    dx = int(30 * math.sin(row['angle']))
                    dy = int(-30 * math.cos(row['angle']))
                    cv2.arrowedLine(frame, (cx, cy), (cx + dx, cy + dy), (0, 0, 255), 2)
            out.write(frame)
        out.release()


if __name__ == '__main__':
    args = parse_args()
    print('Preparing dataset...')
    split_annotations(args)
    unpack_frames(args)
    unpack_labels(args)
    if args.check:
        check_videos(args)
    print('Dataset ready!')
