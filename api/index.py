from flask import Flask, request, jsonify, render_template, send_from_directory
import joblib
import pandas as pd
import os

# Xác định đường dẫn gốc của project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = Flask(
    __name__,
    static_folder=os.path.join(BASE_DIR, 'static'),
    template_folder=os.path.join(BASE_DIR, 'templates')
)

# Load Pipeline mô hình đã lưu (bao gồm Imputer + Scaler + RandomForest Regressor)
MODEL_PATH = os.path.join(BASE_DIR, 'artifacts_housing_final_model.joblib')
model = joblib.load(MODEL_PATH)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/static/<path:filename>")
def serve_static(filename):
    return send_from_directory(app.static_folder, filename)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # 17 đặc trưng đầu vào từ tập dữ liệu kc_house_data.csv
        input_data = pd.DataFrame([{
            "bedrooms": float(data.get("bedrooms", 3)),
            "bathrooms": float(data.get("bathrooms", 2)),
            "sqft_living": float(data.get("sqft_living", 1910)),
            "sqft_lot": float(data.get("sqft_lot", 7618)),
            "floors": float(data.get("floors", 1.5)),
            "waterfront": int(data.get("waterfront", 0)),
            "view": int(data.get("view", 0)),
            "condition": int(data.get("condition", 3)),
            "grade": int(data.get("grade", 7)),
            "sqft_above": float(data.get("sqft_above", 1560)),
            "sqft_basement": float(data.get("sqft_basement", 0)),
            "yr_built": int(data.get("yr_built", 1975)),
            "yr_renovated": int(data.get("yr_renovated", 0)),
            "zipcode": int(data.get("zipcode", 98178)),
            "lat": float(data.get("lat", 47.5718)),
            "long": float(data.get("long", -122.230)),
            "sqft_living15": float(data.get("sqft_living15", 1840)),
            "sqft_lot15": float(data.get("sqft_lot15", 7620))
        }])

        prediction = model.predict(input_data)[0]
        predicted_price = max(0.0, round(float(prediction), 2))

        # Tính giá trên mỗi sqft
        sqft_living = float(data.get("sqft_living", 1))
        price_per_sqft = round(predicted_price / sqft_living, 2) if sqft_living > 0 else 0

        return jsonify({
            "success": True,
            "predicted_price": predicted_price,
            "price_per_sqft": price_per_sqft
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400
