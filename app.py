# from flask import Flask, request, jsonify

# import pickle
# import pandas as pd
# import numpy as np
# from datetime import datetime
# from flask_cors import CORS
# app = Flask(__name__)
# CORS(app, origins="*")

# # Load model and scaler
# model = pickle.load(open("xgboost_model.pkl", "rb"))
# scaler = pickle.load(open("scaler.pkl", "rb"))

# @app.route("/predict", methods=["POST"])
# def predict():
#     try:
#         data = request.get_json()

#         # Extract inputs
#         date_str = data["date"]
#         hour = data["hour"]
#         temperature = data["temperature"]
#         humidity = data["humidity"]
#         wind_speed = data["wind_speed"]
#         visibility = data["visibility"]
#         solar_radiation = data["solar_radiation"]
#         rainfall = data["rainfall"]
#         snowfall = data["snowfall"]
#         seasons = data["seasons"]
#         holiday = data["holiday"]
#         functioning_day = data["functioning_day"]

#         # Encode
#         holiday_dic = {"No Holiday": 0, "Holiday": 1}
#         functioning_day_dic = {"No": 0, "Yes": 1}

#         # Parse date
#         dt = datetime.strptime(date_str, "%d/%m/%Y")
#         day = dt.day
#         month = dt.month
#         year = dt.year
#         week_day = dt.strftime("%A")

#         # Base DataFrame
#         df_u_input = pd.DataFrame([{
#             'Hour': hour,
#             'Temperature(캜)': temperature,
#             'Humidity(%)': humidity,
#             'Wind speed (m/s)': wind_speed,
#             'Visibility (10m)': visibility,
#             'Solar Radiation (MJ/m2)': solar_radiation,
#             'Rainfall(mm)': rainfall,
#             'Snowfall (cm)': snowfall,
#             'Holiday': holiday_dic[holiday],
#             'Functioning Day': functioning_day_dic[functioning_day],
#             'Day': day,
#             'Month': month,
#             'Year': year
#         }])

#         # Season one-hot
#         def seasons_df(season):
#             seasons_names = ['Spring', 'Summer', 'Winter']
#             seasons_data = np.zeros((1, len(seasons_names)), dtype="int")
#             df_seasons = pd.DataFrame(seasons_data, columns=seasons_names)
#             if season in seasons_names:
#                 df_seasons[season] = 1
#             return df_seasons

#         # Weekday one-hot
#         def days_df(week_day):
#             days_names = ['Monday', 'Saturday', 'Sunday', 'Thursday', 'Tuesday', 'Wednesday']
#             days_data = np.zeros((1, len(days_names)), dtype="int")
#             df_days = pd.DataFrame(days_data, columns=days_names)
#             if week_day in days_names:
#                 df_days[week_day] = 1
#             return df_days

#         df_seasons = seasons_df(seasons)
#         df_days = days_df(week_day)

#         # Combine
#         df_for_pred = pd.concat([df_u_input, df_seasons, df_days], axis=1)

#         # Scale and predict
#         data_scaled = scaler.transform(df_for_pred)
#         prediction = model.predict(data_scaled)
#         result = int(prediction[0])

#         return jsonify({"prediction": result, "status": "success"})

#     except Exception as e:
#         return jsonify({"error": str(e), "status": "error"}), 500


# if __name__ == "__main__":
#     app.run(debug=True, port=5000)

from flask import Flask, request, jsonify, Response
import pickle
import pandas as pd
import numpy as np
from datetime import datetime
import io
import csv

app = Flask(__name__)

# ── CORS — Manual Fix (works 100% without flask-cors) ─────────────────────────
@app.after_request
def apply_cors(response):
    response.headers["Access-Control-Allow-Origin"]  = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Accept"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response

@app.route("/predict",     methods=["OPTIONS"])
@app.route("/predict_day", methods=["OPTIONS"])
@app.route("/export_csv",  methods=["OPTIONS"])
@app.route("/health",      methods=["OPTIONS"])
def handle_preflight():
    res = Response()
    res.headers["Access-Control-Allow-Origin"]  = "*"
    res.headers["Access-Control-Allow-Headers"] = "Content-Type, Accept"
    res.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return res, 200

# ── Load model and scaler ─────────────────────────────────────────────────────
model  = pickle.load(open("xgboost_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl",        "rb"))

# ── Helper: Demand Level ──────────────────────────────────────────────────────
def classify_demand(value):
    if value <= 200:   return "Low"
    elif value <= 600: return "Medium"
    else:              return "High"

# ── Helper: Season One-Hot ────────────────────────────────────────────────────
def seasons_df(season):
    names = ['Spring', 'Summer', 'Winter']
    data  = np.zeros((1, len(names)), dtype="int")
    df    = pd.DataFrame(data, columns=names)
    if season in names:
        df[season] = 1
    return df

# ── Helper: Weekday One-Hot ───────────────────────────────────────────────────
def days_df(week_day):
    names = ['Monday', 'Saturday', 'Sunday', 'Thursday', 'Tuesday', 'Wednesday']
    data  = np.zeros((1, len(names)), dtype="int")
    df    = pd.DataFrame(data, columns=names)
    if week_day in names:
        df[week_day] = 1
    return df

# ── Helper: Build Feature Vector ─────────────────────────────────────────────
def make_prediction(hour, temperature, humidity, wind_speed, visibility,
                    solar_radiation, rainfall, snowfall, seasons,
                    holiday, functioning_day, date_str):

    holiday_dic         = {"No Holiday": 0, "Holiday": 1}
    functioning_day_dic = {"No": 0, "Yes": 1}

    dt       = datetime.strptime(date_str, "%d/%m/%Y")
    day      = dt.day
    month    = dt.month
    year     = dt.year
    week_day = dt.strftime("%A")

    df_u_input = pd.DataFrame([{
        'Hour':                    hour,
        'Temperature(캜)':          temperature,
        'Humidity(%)':             humidity,
        'Wind speed (m/s)':        wind_speed,
        'Visibility (10m)':        visibility,
        'Solar Radiation (MJ/m2)': solar_radiation,
        'Rainfall(mm)':            rainfall,
        'Snowfall (cm)':           snowfall,
        'Holiday':                 holiday_dic[holiday],
        'Functioning Day':         functioning_day_dic[functioning_day],
        'Day':                     day,
        'Month':                   month,
        'Year':                    year
    }])

    df_for_pred = pd.concat([df_u_input, seasons_df(seasons), days_df(week_day)], axis=1)
    data_scaled = scaler.transform(df_for_pred)
    prediction  = model.predict(data_scaled)
    return max(0, int(prediction[0]))

# ── Route 1: Single Hour Prediction ──────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data   = request.get_json(force=True)
        result = make_prediction(
            hour             = int(data["hour"]),
            temperature      = float(data["temperature"]),
            humidity         = int(data["humidity"]),
            wind_speed       = float(data["wind_speed"]),
            visibility       = int(data["visibility"]),
            solar_radiation  = float(data["solar_radiation"]),
            rainfall         = float(data["rainfall"]),
            snowfall         = float(data["snowfall"]),
            seasons          = data["seasons"],
            holiday          = data["holiday"],
            functioning_day  = data["functioning_day"],
            date_str         = data["date"]
        )
        return jsonify({
            "prediction":   result,
            "demand_level": classify_demand(result),
            "status":       "success"
        })
    except Exception as e:
        return jsonify({"error": str(e), "status": "error"}), 500

# ── Route 2: Full 24-Hour Forecast ───────────────────────────────────────────
@app.route("/predict_day", methods=["POST"])
def predict_day():
    try:
        data           = request.get_json(force=True)
        hourly_results = []

        for hour in range(24):
            result = make_prediction(
                hour             = hour,
                temperature      = float(data["temperature"]),
                humidity         = int(data["humidity"]),
                wind_speed       = float(data["wind_speed"]),
                visibility       = int(data["visibility"]),
                solar_radiation  = float(data["solar_radiation"]),
                rainfall         = float(data["rainfall"]),
                snowfall         = float(data["snowfall"]),
                seasons          = data["seasons"],
                holiday          = data["holiday"],
                functioning_day  = data["functioning_day"],
                date_str         = data["date"]
            )
            hourly_results.append({
                "hour":         hour,
                "label":        f"{hour:02d}:00",
                "prediction":   result,
                "demand_level": classify_demand(result)
            })

        total     = sum(r["prediction"] for r in hourly_results)
        peak_hour = max(hourly_results, key=lambda x: x["prediction"])

        return jsonify({
            "hourly":            hourly_results,
            "total_day_demand":  total,
            "peak_hour":         peak_hour,
            "status":            "success"
        })
    except Exception as e:
        return jsonify({"error": str(e), "status": "error"}), 500

# ── Route 3: Export History as CSV ───────────────────────────────────────────
@app.route("/export_csv", methods=["POST"])
def export_csv():
    try:
        data    = request.get_json(force=True)
        history = data.get("history", [])
        output  = io.StringIO()
        writer  = csv.writer(output)

        writer.writerow([
            "Date", "Hour", "Temperature (°C)", "Humidity (%)",
            "Wind Speed (m/s)", "Visibility (10m)", "Solar Radiation (MJ/m2)",
            "Rainfall (mm)", "Snowfall (cm)", "Season", "Holiday",
            "Functioning Day", "Predicted Bikes", "Demand Level"
        ])
        for row in history:
            writer.writerow([
                row.get("date",""),           row.get("hour",""),
                row.get("temperature",""),    row.get("humidity",""),
                row.get("wind_speed",""),     row.get("visibility",""),
                row.get("solar_radiation",""),row.get("rainfall",""),
                row.get("snowfall",""),       row.get("seasons",""),
                row.get("holiday",""),        row.get("functioning_day",""),
                row.get("prediction",""),     row.get("demand_level","")
            ])

        output.seek(0)
        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=prediction_history.csv"}
        )
    except Exception as e:
        return jsonify({"error": str(e), "status": "error"}), 500

# ── Route 4: Health Check ─────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":   "online",
        "model":    "XGBoost Regressor",
        "accuracy": "94.8% R² Score",
        "version":  "2.0"
    })

# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, port=8000)