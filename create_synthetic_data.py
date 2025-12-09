import numpy as np
import pandas as pd

np.random.seed(42)

dates = pd.date_range("2024-01-01", periods=180, freq="D")
menu_items = ["veg_thali", "nonveg_thali", "idli_sambar", "paneer_bowl"]

rows = []
for d in dates:
    dow = d.weekday()  # 0=Mon
    is_weekend = 1 if dow >= 5 else 0
    temp = np.random.normal(30 - 5*is_weekend, 2)  # slightly cooler weekends
    is_holiday = 1 if d.day in (26, 15) else 0
    is_event = np.random.binomial(1, 0.05)

    for item in menu_items:
        base = {
            "veg_thali": 60,
            "nonveg_thali": 40,
            "idli_sambar": 55,
            "paneer_bowl": 45
        }[item]

        noise = np.random.normal(0, 8)
        weekend_boost = 10 * is_weekend
        holiday_boost = 8 * is_holiday
        event_boost = 5 * is_event

        qty = max(
            5,
            int(base + weekend_boost + holiday_boost + event_boost - 0.4*temp + noise)
        )

        rows.append({
            "date": d.date(),
            "menu_item": item,
            "qty_sold": qty,
            "temperature": round(temp, 1),
            "is_holiday": is_holiday,
            "is_event": is_event
        })

df = pd.DataFrame(rows)
df.to_csv("data/sales_data.csv", index=False)
print("Saved to data/sales_data.csv")
