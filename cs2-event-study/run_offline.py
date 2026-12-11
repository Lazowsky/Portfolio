"""Reproduce the study using sanitized cached observations; no network or login."""
from pathlib import Path
import shutil
import sys
import requests
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
import chapter4_analysis as study

def deny_network(*args, **kwargs):
    raise RuntimeError('Offline reproduction cannot make network requests.')

def main():
    requests.sessions.Session.request = deny_network
    output = ROOT / 'outputs'
    paths = study.make_paths(output)
    shutil.copytree(ROOT / 'data/raw_cache', paths.raw_cache, dirs_exist_ok=True)
    config = study.validate_config(study.pd.read_csv(ROOT / 'src/study_config.csv'))
    data = study.load_daily_cache(config['item'].unique(), paths)
    data = study.attach_analysis_currency(data, 'PLN', paths, config)
    results = study.analyse(config, data, paths, strict_quality=True)
    study.export_tables(results, paths)
    study.write_analysis_summary(config, results, paths)
    groups = study.pd.read_csv(paths.tables / '04_group_window_car.csv')
    groups['transformed_mean_log_car_pct'] = 100 * study.np.expm1(groups['mean_car_log'])
    groups.to_csv(paths.tables / '16_thesis_group_metric.csv', index=False)
    print('Reproduction complete: outputs/tables and outputs/charts')

if __name__ == '__main__':
    main()
