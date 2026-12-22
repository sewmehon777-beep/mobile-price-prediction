
import gradio as gr
import joblib
import pandas as pd
import os

# ============================================================
# 1. LOAD THE TRAINED MODEL
# ============================================================

model = joblib.load("mobile_price_prediction_model.pkl")

feature_names = list(model.feature_names_in_)

category_names = {
    0: "Low",
    1: "Medium",
    2: "High",
    3: "Very High"
}

# ============================================================
# 2. PREDICTION FUNCTION
# ============================================================

def predict_mobile_price(
    battery_power,
    blue,
    clock_speed,
    dual_sim,
    fc,
    four_g,
    int_memory,
    m_dep,
    mobile_wt,
    n_cores,
    pc,
    px_height,
    px_width,
    ram,
    sc_h,
    sc_w,
    talk_time,
    three_g,
    touch_screen,
    wifi
):

    input_data = pd.DataFrame(
        [[
            battery_power, blue, clock_speed, dual_sim,
            fc, four_g, int_memory, m_dep, mobile_wt,
            n_cores, pc, px_height, px_width, ram,
            sc_h, sc_w, talk_time, three_g,
            touch_screen, wifi
        ]],
        columns=feature_names
    )

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    predicted_category = category_names[prediction]

    scores = {
        category_names[int(class_id)]: float(probability)
        for class_id, probability in zip(
            model.classes_, probabilities
        )
    }

    return (
        f"Predicted Price Category: {predicted_category}",
        scores
    )

# ============================================================
# 3. CREATE THE INTERACTIVE DASHBOARD
# ============================================================

dashboard = gr.Interface(

    fn=predict_mobile_price,

    inputs=[

        gr.Number(label="Battery Power", value=1500),
        gr.Dropdown(choices=[0, 1], value=1, label="Bluetooth"),
        gr.Number(label="Clock Speed", value=2.0),
        gr.Dropdown(choices=[0, 1], value=1, label="Dual SIM"),
        gr.Number(label="Front Camera (MP)", value=5),
        gr.Dropdown(choices=[0, 1], value=1, label="4G Support"),
        gr.Number(label="Internal Memory (GB)", value=32),
        gr.Number(label="Mobile Depth", value=0.5),
        gr.Number(label="Mobile Weight", value=150),
        gr.Dropdown(choices=list(range(1, 9)), value=4,
                    label="Number of Cores"),
        gr.Number(label="Primary Camera (MP)", value=13),
        gr.Number(label="Pixel Height", value=800),
        gr.Number(label="Pixel Width", value=1200),
        gr.Number(label="RAM (MB)", value=3000),
        gr.Number(label="Screen Height", value=15),
        gr.Number(label="Screen Width", value=7),
        gr.Number(label="Talk Time (hours)", value=12),
        gr.Dropdown(choices=[0, 1], value=1, label="3G Support"),
        gr.Dropdown(choices=[0, 1], value=1, label="Touch Screen"),
        gr.Dropdown(choices=[0, 1], value=1, label="Wi-Fi")

    ],

    outputs=[

        gr.Textbox(label="Predicted Price Category"),
        gr.Label(label="Prediction Scores for Four Categories")

    ],

    title="Mobile Phone Price Prediction System",

    description=(
        "Predict mobile phone price categories using a trained "
        "Random Forest Machine Learning model. "
        "Categories: Low, Medium, High, and Very High. "
        "For educational purposes."
    ),

    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate"
    )

)

# ============================================================
# 4. LAUNCH APPLICATION
# ============================================================

if __name__ == "__main__":
    dashboard.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 10000))
    )
