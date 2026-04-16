#!/usr/bin/env python3
"""
Spark STGCN Full Pipeline Wrapper
Run: python app_spark.py from project root.
"""

import subprocess
import sys
from pathlib import Path
import pandas as pd
import numpy as np

def ensure_jar():
    jar_path = Path('IV project/spark_scala/target/scala-2.13/covid-stgcn-spark_2.13-1.0.jar')
    if not jar_path.exists():
        print('❌ JAR missing. Build: cd "IV project/spark_scala" && sbt.bat clean assembly')
        return None
    print(f'✅ JAR: {jar_path}')
    return jar_path

def run_spark_step(jar_path, step_name, class_suffix):
    class_name = f'covid.stgcn.{class_suffix}'
    cmd = [
        'spark-submit',
        '--class', class_name,
        '--master', 'local[*]',
        '--driver-memory', '4g',
        str(jar_path)
    ]
    print(f'Executing: {" ".join(cmd)}')
    result = subprocess.run(cmd, cwd='IV project/spark_scala', capture_output=True, text=True)
    print(f'{step_name} log: {result.stdout[:800]}...')
    if result.stderr:
        print(f'{step_name} error: {result.stderr[:800]}...')
    return result.returncode == 0

if __name__ == '__main__':
    print('🚀 STGCN Spark Pipeline v1.0')
    print('=' * 60)
    
    jar_path = ensure_jar()
    if not jar_path:
        sys.exit(1)
    
    steps = [
        ('Preprocess', 'PreprocessApp'),
        ('Training', 'TrainSTGCN'),
        ('Prediction', 'PredictSTGCN')
    ]
    
    success = True
    for name, class_suffix in steps:
        print(f'\n🔄 {name}...')
        if not run_spark_step(jar_path, name, class_suffix):
            success = False
            print(f'❌ {name} failed')
    
    if success:
        # Finalize pred_output.npy
        try:
            pred_df = pd.read_parquet('dataset/pred_output.parquet')
            np.save('dataset/pred_output.npy', pred_df['prediction'].values)
            print('\n🎉 PIPELINE COMPLETE!')
            print('✅ dataset/pred_output.npy ready')
            print('📈 Visualize: python plot_globe.py')
        except Exception as e:
            print(f'⚠️  npy export failed: {e}')
    else:
        print('\n⚠️ Pipeline failed. Check logs.')
    
    print('\nScale test: python synthetic_data.py --nodes 10000')
    print('Docker: docker compose up')
