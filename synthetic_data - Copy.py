import pandas as pd
import numpy as np
import argparse

def generate_synthetic(n_nodes=10000, n_days=1143):
    dates = pd.date_range('2020-01-01', periods=n_days).strftime('%m/%d/%y')
    countries = [f'Region_{i}' for i in range(n_nodes)]
    lat = np.random.uniform(-90,90, n_nodes)
    lon = np.random.uniform(-180,180, n_nodes)
    
    data = np.cumsum(np.random.exponential(10, (n_nodes, n_days)), axis=1) + np.random.normal(0,5,n_nodes*n_days).reshape(n_nodes,n_days)
    
    df = pd.DataFrame(data.T, columns=countries)
    df['date'] = dates
    df.to_csv('synthetic_covid.csv', index=False)
    
    coords_df = pd.DataFrame({'country': countries, 'Lat': lat, 'Lon': lon})
    coords_df.to_csv('synthetic_countries.csv', index=False)
    
    print(f"✅ Synthetic data: {n_nodes} nodes, {n_days} days")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--nodes', type=int, default=10000)
    args = parser.parse_args()
    generate_synthetic(args.nodes)

