from flask import Flask, render_template_string, request
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Пути к файлам
MODEL_PATH = os.path.join('notebooks', 'models', 'taxi_model.pkl')
model = None
preprocessor = None

# Загрузка модели
if os.path.exists(MODEL_PATH):
    try:
        pipeline = joblib.load(MODEL_PATH)
        # Если сохранён весь pipeline
        if hasattr(pipeline, 'named_steps'):
            model = pipeline
        else:
            # Если сохранена только модель
            model = pipeline
        print("✅ Модель успешно загружена")
    except Exception as e:
        print(f"⚠️  Ошибка загрузки модели: {e}")
else:
    print("⚠️  Модель не найдена. Сначала обучите модель в notebook.")

# HTML шаблон
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🚕 Прогноз спроса на такси</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 20px;
        }
        .container {
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            padding: 40px;
            max-width: 500px;
            width: 100%;
        }
        h1 {
            color: #333;
            margin-bottom: 10px;
            font-size: 28px;
            text-align: center;
        }
        .subtitle {
            color: #666;
            text-align: center;
            margin-bottom: 30px;
            font-size: 14px;
        }
        .form-group { margin-bottom: 20px; }
        label {
            display: block;
            margin-bottom: 8px;
            color: #444;
            font-weight: 600;
            font-size: 14px;
        }
        input, select {
            width: 100%;
            padding: 12px 16px;
            border: 2px solid #e1e1e1;
            border-radius: 10px;
            font-size: 16px;
            transition: border-color 0.3s;
        }
        input:focus, select:focus {
            outline: none;
            border-color: #667eea;
        }
        .checkbox-group {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .checkbox-group input { width: auto; cursor: pointer; }
        button {
            width: 100%;
            padding: 16px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 10px;
            font-size: 18px;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.2s;
        }
        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(102, 126, 234, 0.4);
        }
        .result {
            margin-top: 25px;
            padding: 25px;
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            border-radius: 15px;
            text-align: center;
            color: white;
            animation: slideIn 0.3s;
        }
        @keyframes slideIn {
            from { opacity: 0; transform: translateY(-10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .result-value {
            font-size: 48px;
            font-weight: bold;
            margin: 10px 0;
        }
        .error {
            background: #fee;
            color: #c33;
            padding: 15px;
            border-radius: 10px;
            margin-top: 20px;
            text-align: center;
        }
        .info {
            background: #f0f7ff;
            border-left: 4px solid #667eea;
            padding: 12px 16px;
            border-radius: 6px;
            margin-bottom: 25px;
            font-size: 14px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🚕 Прогноз спроса на такси</h1>
        <p class="subtitle">Предсказание количества заказов за 30 минут</p>
        
        {% if not model_loaded %}
        <div class="error">
            ⚠️ Модель не загружена. Сначала обучите модель в notebook.
        </div>
        {% endif %}
        
        <div class="info">💡 Заполните параметры для получения прогноза</div>
        
        <form method="POST">
            <div class="form-group">
                <label for="location">📍 Район города</label>
                <select name="location" id="location" required>
                    <option value="Центр">Центр</option>
                    <option value="Аэропорт">Аэропорт</option>
                    <option value="Спальный район">Спальный район</option>
                    <option value="Деловой квартал">Деловой квартал</option>
                </select>
            </div>
            
            <div class="form-group">
                <label for="hour">🕐 Час суток (0-23)</label>
                <input type="number" name="hour" id="hour" min="0" max="23" value="12" required>
            </div>
            
            <div class="form-group">
                <label for="temperature">🌡️ Температура (°C)</label>
                <input type="number" name="temperature" id="temperature" min="-30" max="40" value="20" step="0.5" required>
            </div>
            
            <div class="form-group">
                <label for="dayofweek">📅 День недели</label>
                <select name="dayofweek" id="dayofweek" required>
                    <option value="0">Понедельник</option>
                    <option value="1">Вторник</option>
                    <option value="2">Среда</option>
                    <option value="3">Четверг</option>
                    <option value="4">Пятница</option>
                    <option value="5">Суббота</option>
                    <option value="6">Воскресенье</option>
                </select>
            </div>
            
            <div class="form-group">
                <div class="checkbox-group">
                    <input type="checkbox" name="is_rain" id="is_rain" value="1">
                    <label for="is_rain" style="margin: 0; cursor: pointer;">🌧️ Идёт дождь</label>
                </div>
            </div>
            
            <button type="submit">🔮 Получить прогноз</button>
        </form>
        
        {% if prediction is not none %}
        <div class="result">
            <div class="result-label">Ожидаемый спрос</div>
            <div class="result-value">{{ prediction }}</div>
            <div class="result-label">заказов за 30 минут</div>
        </div>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    model_loaded = model is not None
    
    if request.method == 'POST' and model_loaded:
        try:
            # Получение данных из формы
            location = request.form['location']
            hour = int(request.form['hour'])
            temperature = float(request.form['temperature'])
            is_rain = 1 if request.form.get('is_rain') else 0
            dayofweek = int(request.form['dayofweek'])
            is_weekend = 1 if dayofweek >= 5 else 0
            
            # Создание DataFrame
            input_data = pd.DataFrame({
                'location': [location],
                'temperature': [temperature],
                'is_rain': [is_rain],
                'hour': [hour],
                'dayofweek': [dayofweek],
                'is_weekend': [is_weekend]
            })
            
            # Предсказание
            pred = model.predict(input_data)[0]
            prediction = max(0, int(round(pred)))
            
        except Exception as e:
            print(f"❌ Ошибка при предсказании: {e}")
            prediction = None
    
    return render_template_string(HTML_TEMPLATE, prediction=prediction, model_loaded=model_loaded)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)