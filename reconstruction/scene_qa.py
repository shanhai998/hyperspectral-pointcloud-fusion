"""Check an existing scene screen or prepare one from the clear observations."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from filelock import FileLock
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'fusion'))

from opf_hsi.common import load_config, save_json, write_csv
from hdrf.data import load_observations
from hdrf.qa import load_frozen_scene_qa, scene_radiometric_qa
from hdrf.runtime import clear_thresholds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(PROJECT / 'config/hpf_v1_point.yaml'))
    parser.add_argument('--prepare-if-missing', action='store_true',
                        help='Screen the current dataset if it has no scene_qa.json yet.')
    args = parser.parse_args()
    cfg = load_config(args.config)
    observations = Path(cfg['dirs']['observations'])
    record_path = observations.parent / 'scene_qa.json'

    if args.prepare_if_missing and not record_path.exists():
        ps, fv = clear_thresholds(cfg)
        data = load_observations(observations, clear_only=True, min_p_self=ps, min_f_valid=fv,
                                 apply_qa=False, log=print)
        result = scene_radiometric_qa(data, 'GL', z_max=6.0, s_min=0.10, log=print)
        result['observations'] = str(observations)
        with TemporaryDirectory(prefix='scene_qa_', dir=observations.parent) as temp:
            staged = Path(temp)
            save_json(result, staged / record_path.name)
            write_csv(pd.DataFrame(result['scenes']), staged / 'scene_qa.csv')
            # The JSON is the completion marker. Recheck it while holding the writer lock.
            with FileLock(str(record_path.with_suffix('.lock'))):
                if not record_path.exists():
                    (staged / 'scene_qa.csv').replace(observations.parent / 'scene_qa.csv')
                    (staged / record_path.name).replace(record_path)
    record = load_frozen_scene_qa(record_path)
    excluded = sum(bool(scene.get('excluded')) for scene in record['scenes'])
    print(f'{record_path} ({excluded} excluded scenes)')


if __name__ == '__main__':
    main()
