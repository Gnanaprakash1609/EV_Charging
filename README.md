# EV Charging Station Usage Modelling

An analysis workflow for exploring EV charging demand, forecasting hourly energy use, segmenting stations, and ranking candidate infrastructure sites.

## Run

Requires Python 3.9 or newer.

```powershell
python -m pip install -r requirements.txt
python ev_analysis.py
```

With a real CSV:

```powershell
python ev_analysis.py path\to\charging_sessions.csv
```

The CSV must include `station_id`, `latitude`, `longitude`, `connection_time`, `disconnect_time`, and `energy_kwh`. The script parses the two time columns as dates. Without a CSV argument, it generates a reproducible synthetic dataset (seed 42); synthetic results are not measurements of actual charging stations.

## Outputs

The script writes a JSON summary, station and segment CSVs, and PNG charts to the current directory. The checked-in files are outputs from the synthetic dataset.

## Dependencies

See [requirements.txt](requirements.txt).
