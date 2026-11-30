"""Verify published representative H.264 videos against recorded frame times."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def probe(path):
    raw = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=codec_name,width,height,r_frame_rate,has_b_frames:frame=key_frame,pict_type,best_effort_timestamp_time',
        '-of', 'json', str(path)], text=True)
    data = json.loads(raw); stream = data['streams'][0]; frames = data['frames']
    if (stream['codec_name'], stream['width'], stream['height'], stream['r_frame_rate'], stream['has_b_frames']) != ('h264',1280,960,'50/1',0):
        raise ValueError(f'wrong encoding: {path}: {stream}')
    if any(f['pict_type'] == 'B' for f in frames):
        raise ValueError(f'B frame: {path}')
    keys = [i for i, frame in enumerate(frames) if frame['key_frame'] == 1]
    if not keys or keys[0] != 0:
        raise ValueError(f'missing initial keyframe: {path}')
    gap = max([b-a for a,b in zip(keys,keys[1:])] + [len(frames)-keys[-1]])
    if gap > 12:
        raise ValueError(f'GOP longer than 12 frames: {path}')
    return stream, frames, gap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gallery', type=Path)
    args = parser.parse_args()
    for manifest_path in sorted(args.gallery.glob('*/manifest.json')):
        root = manifest_path.parent
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        verified = []
        for mode, episodes in manifest['episodes'].items():
            for seed, metadata in episodes.items():
                video = root / metadata['video']
                if sha(video) != metadata['video_sha256']:
                    raise ValueError(f'video hash changed: {video}')
                source = json.loads((root/'data'/mode/(seed+'.json')).read_text(encoding='utf-8'))
                stream, frames, gap = probe(video)
                if len(frames) != len(source['frames']):
                    raise ValueError(f'frame count mismatch: {video}')
                for index, (frame, recorded) in enumerate(zip(frames, source['frames'], strict=True)):
                    pts = float(frame['best_effort_timestamp_time'])
                    if abs(pts-index/50) > 1e-6 or abs(pts-recorded['t']) > 1e-6:
                        raise ValueError(f'frame timestamp mismatch: {video} frame {index}')
                verified.append(dict(video=metadata['video'], sha256=metadata['video_sha256'],
                    frames=len(frames), max_gop=gap, no_b_frames=True, stream=stream,
                    camera=metadata['recording']['cameras'][0], timestamps_match=True))
        (root/'encoding_verification.json').write_text(json.dumps({'videos':verified}, indent=2, ensure_ascii=False), encoding='utf-8')
        print(root.name, len(verified), 'videos verified', flush=True)


if __name__ == '__main__':
    main()
