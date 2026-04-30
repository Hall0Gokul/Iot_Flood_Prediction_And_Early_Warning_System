
import pandas as pd

# ─────────────────────────────────────────────
# HELPER: FORCE DATETIME
# ─────────────────────────────────────────────
def force_datetime(df):
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df = df.dropna(subset=['timestamp'])
    return df


# ─────────────────────────────────────────────
# 1. LOAD FILES
# ─────────────────────────────────────────────
rain = pd.read_csv("/home/gokul/Documents/IOT_PRO/Before cleaning/Rainfall.csv")
discharge = pd.read_csv("/home/gokul/Documents/IOT_PRO/Before cleaning/river_discharge_2021.csv")
water = pd.read_csv("/home/gokul/Documents/IOT_PRO/Before cleaning/Water_level(2021).csv")
flow = pd.read_csv("/home/gokul/Documents/IOT_PRO/Before cleaning/flow_velocity_2021.csv")
soil = pd.read_csv("/home/gokul/Documents/IOT_PRO/Before cleaning/soil_moisture_2021.csv")
turb = pd.read_csv("/home/gokul/Documents/IOT_PRO/Before cleaning/turbidity_2021.csv")


# ─────────────────────────────────────────────
# 2. CLEAN RAINFALL (IMD FORMAT)
# ─────────────────────────────────────────────
rain = rain.rename(columns={
    "Date": "timestamp",
    "Avg_rainfall": "rainfall_24h_mm"
})

rain = rain[['timestamp', 'rainfall_24h_mm']]
rain = force_datetime(rain)

# average if multiple entries per day
rain = rain.set_index('timestamp').resample('D').mean().reset_index()


# ─────────────────────────────────────────────
# 3. CLEAN DISCHARGE
# ─────────────────────────────────────────────
discharge = discharge[['timestamp', 'discharge_m3s']]
discharge = force_datetime(discharge)


# ─────────────────────────────────────────────
# 4. CLEAN WATER LEVEL (CRITICAL FIX)
# ─────────────────────────────────────────────
water = water.rename(columns={
    "Data Acquisition Time": "timestamp",
    "River Water Level Telemetry Hourly (meter)": "water_level_m"
})

# Fix format: DD-MM-YYYY HH:MM
water['timestamp'] = pd.to_datetime(
    water['timestamp'],
    format='%d-%m-%Y %H:%M',
    errors='coerce'
)

water = water.dropna(subset=['timestamp'])
water = water[['timestamp', 'water_level_m']]

# remove duplicates
water = water.drop_duplicates(subset=['timestamp'])

# convert hourly → daily mean (keeps datetime type!)
water = water.set_index('timestamp').resample('D').mean().reset_index()


# ─────────────────────────────────────────────
# 5. CLEAN SIMPLE FILES
# ─────────────────────────────────────────────
def clean_simple(df, col_name):
    df.columns = ['timestamp', col_name]
    df = force_datetime(df)
    df = df.drop_duplicates(subset='timestamp')
    return df

flow = clean_simple(flow, 'flow_velocity_ms')
soil = clean_simple(soil, 'soil_moisture_pct')
turb = clean_simple(turb, 'turbidity_ntu')


# ─────────────────────────────────────────────
# 🔍 DEBUG: CHECK TYPES (optional)
# ─────────────────────────────────────────────
for name, df_ in {
    "rain": rain,
    "discharge": discharge,
    "water": water,
    "flow": flow,
    "soil": soil,
    "turb": turb
}.items():
    print(f"{name}: {df_['timestamp'].dtype}")


# ─────────────────────────────────────────────
# 6. MERGE ALL DATASETS
# ─────────────────────────────────────────────
df = rain.merge(discharge, on='timestamp', how='outer') \
         .merge(water, on='timestamp', how='outer') \
         .merge(flow, on='timestamp', how='outer') \
         .merge(soil, on='timestamp', how='outer') \
         .merge(turb, on='timestamp', how='outer')


# ─────────────────────────────────────────────
# 7. SORT + HANDLE MISSING VALUES
# ─────────────────────────────────────────────
df = df.sort_values('timestamp').reset_index(drop=True)

# forward fill (time-series best practice)
df = df.ffill()

# fill remaining with median
df = df.fillna(df.median(numeric_only=True))


# ─────────────────────────────────────────────
# 8. FINAL CLEANING
# ─────────────────────────────────────────────
df = df[df['water_level_m'] >= 0]
df = df[df['flow_velocity_ms'] >= 0]

df['soil_moisture_pct'] = df['soil_moisture_pct'].clip(0, 100)
df['turbidity_ntu'] = df['turbidity_ntu'].clip(0, 2000)


# ─────────────────────────────────────────────
# 9. CREATE FLOOD LABEL
# ─────────────────────────────────────────────
DANGER_LEVEL = 8.0  #  adjust if needed
df['flood_event'] = (df['water_level_m'] > DANGER_LEVEL).astype(int)


# ─────────────────────────────────────────────
# 10. SAVE FINAL DATASET
# ─────────────────────────────────────────────
df.to_csv("flood_dataset_2021_final.csv", index=False)

print("\n DONE!")
print("Saved as: flood_dataset_2021_final.csv")
print("Shape:", df.shape)
print(df.head())