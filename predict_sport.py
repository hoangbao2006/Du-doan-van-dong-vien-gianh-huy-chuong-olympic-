import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

# Dữ liệu giả định (bạn cần thay thế bằng dữ liệu thực)
data = {
    'Nation': ['USA', 'CHN', 'USA', 'GBR', 'RUS', 'CHN', 'USA', 'GBR', 'JPN', 'RUS', 'VIE', 'THA'],
    'Sport': ['Athletics', 'Gymnastics', 'Swimming', 'Cycling', 'Athletics', 'Swimming', 'Gymnastics', 'Cycling', 'Judo', 'Weightlifting', 'Shooting', 'Taekwondo'],
    'Age': [25, 20, 22, 28, 26, 19, 23, 29, 24, 27, 30, 21],
    'Previous_Medals': [2, 1, 3, 0, 1, 0, 1, 2, 1, 0, 1, 0],
    'GDP_Per_Capita': [60000, 10000, 62000, 45000, 12000, 11000, 61000, 46000, 40000, 13000, 3000, 7000],
    'Is_Host_Country': [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0], # 1 nếu quốc gia là chủ nhà
    'Medal_Won': [1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0] # Biến mục tiêu: 1 nếu giành huy chương, 0 nếu không
}
df = pd.DataFrame(data)

# Định nghĩa các đặc trưng (X) và biến mục tiêu (y)
X = df.drop('Medal_Won', axis=1)
y = df['Medal_Won']

# Định nghĩa các cột số và phân loại
numerical_features = ['Age', 'Previous_Medals', 'GDP_Per_Capita']
categorical_features = ['Nation', 'Sport']

# Tạo pipeline cho tiền xử lý
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# Xây dựng Pipeline cho mô hình phân loại (ví dụ: Random Forest)
model_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                               ('classifier', RandomForestClassifier(random_state=42))])

# Chia dữ liệu
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Huấn luyện mô hình
model_pipeline.fit(X_train, y_train)

# Dự đoán và đánh giá
y_pred = model_pipeline.predict(X_test)

print("Độ chính xác:", accuracy_score(y_test, y_pred))
print("\nBáo cáo phân loại:\n", classification_report(y_test, y_pred))
print("\nMa trận nhầm lẫn:\n", confusion_matrix(y_test, y_pred))

# Lưu mô hình (nếu đã hài lòng)
joblib.dump(model_pipeline, 'olympic_medal_predictor.pkl')

# Ví dụ dự đoán cho một vận động viên mới
new_athlete = pd.DataFrame([[
    'JPN', 'Judo', 25, 1, 42000, 1 # Nhật Bản, Judo, 25 tuổi, 1 huy chương trước, GDP 42k, là nước chủ nhà
]], columns=['Nation', 'Sport', 'Age', 'Previous_Medals', 'GDP_Per_Capita', 'Is_Host_Country'])

prediction = model_pipeline.predict(new_athlete)
print(f"\nDự đoán vận động viên mới có giành huy chương không: {'Có' if prediction[0] == 1 else 'Không'}")