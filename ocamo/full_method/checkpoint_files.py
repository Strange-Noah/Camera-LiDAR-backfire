"""Record actual sensor identities for each cumulative checkpoint."""
import argparse
import csv
import json
from pathlib import Path

from expanded_preselection import available_keyframes
from run import write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoints',type=Path,required=True)
    p.add_argument('--c0-labels',type=Path,required=True)
    p.add_argument('--audit',type=Path,required=True)
    p.add_argument('--roots',type=Path,nargs='+',required=True)
    a=p.parse_args()
    checkpoints=json.loads((a.checkpoints/'checkpoints.json').read_text())['checkpoints']
    audit=json.loads(a.audit.read_text())
    c0=json.loads(a.c0_labels.read_text())['train']
    expanded=json.loads((a.checkpoints/'expanded-labels.json').read_text())['train']
    observations,_=available_keyframes(a.roots,audit['frozen_online_scenes'])
    by_camera={r['camera']['token']:r for scene in audit['splits']['train'] for r in observations[scene]}
    counts={}
    for cp in checkpoints:
        labels=c0 if cp['checkpoint']=='C0' else expanded
        if len(labels)!=cp['training_frames']:
            raise ValueError('Label count differs from checkpoint')
        files=set()
        with (a.checkpoints/(cp['checkpoint']+'-sensor-files.csv')).open('x',newline='') as stream:
            writer=csv.writer(stream,lineterminator='\n')
            writer.writerow(['scene','camera_token','lidar_token','root','camera_filename','lidar_filename'])
            for row in labels:
                observation=by_camera[row['camera_token']]
                root=observation['root']
                camera,lidar=observation['camera'],observation['lidar']
                for record in (camera,lidar):
                    path=(root/record['filename']).resolve()
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    files.add(str(path))
                writer.writerow([row['scene'],camera['token'],lidar['token'],root,
                                 camera['filename'],lidar['filename']])
        counts[cp['checkpoint']]={'paired_frames':len(labels),'unique_sensor_files':len(files),
                                  'scenes':len({r['scene'] for r in labels})}
    write_json(a.checkpoints/'sensor-file-counts.json',counts)


if __name__=='__main__':
    main()
