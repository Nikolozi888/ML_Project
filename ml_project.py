import pandas as pd
import math

from sklearn.model_selection import train_test_split

from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn import svm
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

import matplotlib.pyplot as plt

data = pd.read_csv("ai_jobs_market_2025_2026.csv")

print(data.shape)
print(data.isna().sum())
print("duplicate rows:", data.duplicated().sum())
print(data.head())

data = data.drop(columns=["job_id"])

data = data.drop(columns=["salary_min_usd", "salary_max_usd", "salary_tier"])

data = data.drop(columns=["job_title", "city", "country"])

data["skill_count"] = data["required_skills"].str.split("|").str.len()
data = data.drop(columns=["required_skills"])

print(data.isna().sum())

data = pd.get_dummies(data, columns=["job_category", "experience_level",
                                      "education_required", "remote_work",
                                      "company_size", "industry"])

print(data.dtypes)
print(data.head())

labels = data["annual_salary_usd"]
evidence = data.drop(columns=["annual_salary_usd"])

X_training, X_testing, y_training, y_testing = train_test_split(evidence, labels, test_size=0.2, random_state=13)

print(X_training[:5])

model1 = Ridge()
model2 = DecisionTreeRegressor(random_state=10)
model3 = RandomForestRegressor(n_estimators=150, random_state=10)

model1.fit(X_training, y_training)
model2.fit(X_training, y_training)
model3.fit(X_training, y_training)

predictions1 = model1.predict(X_testing)
predictions2 = model2.predict(X_testing)
predictions3 = model3.predict(X_testing)

mse1 = mean_squared_error(y_testing, predictions1)
rmse1 = math.sqrt(mse1)
r2_1 = r2_score(y_testing, predictions1)

mse2 = mean_squared_error(y_testing, predictions2)
rmse2 = math.sqrt(mse2)
r2_2 = r2_score(y_testing, predictions2)

mse3 = mean_squared_error(y_testing, predictions3)
rmse3 = math.sqrt(mse3)
r2_3 = r2_score(y_testing, predictions3)

print(f"{type(model1).__name__} - RMSE: {round(rmse1,4)}, R2: {round(r2_1,4)}")
print(f"{type(model2).__name__} - RMSE: {round(rmse2,4)}, R2: {round(r2_2,4)}")
print(f"{type(model3).__name__} - RMSE: {round(rmse3,4)}, R2: {round(r2_3,4)}")

compare = pd.DataFrame({"real": y_testing, "pred_linear": predictions1, "pred_forest": predictions3})
compare["error_linear"] = compare["real"] - compare["pred_linear"]
compare["error_forest"] = compare["real"] - compare["pred_forest"]
print(compare.head(10))

plt.scatter(y_testing, predictions1, alpha=0.4, label="LinearRegression")
plt.scatter(y_testing, predictions2, alpha=0.4, label="DecisionTree")
plt.scatter(y_testing, predictions3, alpha=0.4, label="RandomForest")
plt.plot([y_testing.min(), y_testing.max()], [y_testing.min(), y_testing.max()], color="red")
plt.xlabel("real salary")
plt.ylabel("predicted salary")
plt.legend()
plt.title("real vs predicted annual_salary_usd")
plt.savefig("regression_real_vs_pred.png")
plt.close()

plt.bar([type(model1).__name__, type(model2).__name__, type(model3).__name__], [r2_1, r2_2, r2_3])
plt.ylabel("R2 score")
plt.title("regression models R2 comparison")
plt.savefig("regression_r2.png")
plt.close()

print("===============")

mean_salary = data["annual_salary_usd"].mean()
print("mean salary:", mean_salary)

data["salary_class"] = [1 if s > mean_salary else 0 for s in data["annual_salary_usd"]]
print(data["salary_class"].value_counts())

labels_c = data["salary_class"]
evidence_c = data.drop(columns=["annual_salary_usd", "salary_class"])

X_training_c, X_testing_c, y_training_c, y_testing_c = train_test_split(evidence_c, labels_c, test_size=0.2, random_state=15)

model4 = RandomForestClassifier(n_estimators=150, random_state=10)
model5 = svm.SVC()
model6 = GradientBoostingClassifier(random_state=10)

model4.fit(X_training_c, y_training_c)

scaler = StandardScaler()
X_training_scaled = scaler.fit_transform(X_training_c)
X_testing_scaled = scaler.transform(X_testing_c)
model5.fit(X_training_scaled, y_training_c)

model6.fit(X_training_c, y_training_c)

predictions4 = model4.predict(X_testing_c)
predictions5 = model5.predict(X_testing_scaled)
predictions6 = model6.predict(X_testing_c)

correct4 = sum([y == p for y, p in zip(y_testing_c, predictions4)])
incorrect4 = sum([y != p for y, p in zip(y_testing_c, predictions4)])
correct5 = sum([y == p for y, p in zip(y_testing_c, predictions5)])
incorrect5 = sum([y != p for y, p in zip(y_testing_c, predictions5)])
correct6 = sum([y == p for y, p in zip(y_testing_c, predictions6)])
incorrect6 = sum([y != p for y, p in zip(y_testing_c, predictions6)])
total_c = len(predictions4)

print(f"Results for model {type(model4).__name__}")
print(f"Correct: {correct4}")
print(f"Incorrect: {incorrect4}")
print(f"Accuracy: {100 * correct4 / total_c}%")

precision_4 = precision_score(y_testing_c, predictions4)
recall_4 = recall_score(y_testing_c, predictions4)
f1_4 = f1_score(y_testing_c, predictions4)
print(f"Precision for {type(model4).__name__}:  {round(precision_4, 4)}")
print(f"Recall for {type(model4).__name__}:    {round(recall_4, 4)}")
print(f"F1 Score fir {type(model4).__name__}:  {round(f1_4, 4)}")
print("---------------")

print(f"Results for model {type(model5).__name__}")
print(f"Correct: {correct5}")
print(f"Incorrect: {incorrect5}")
print(f"Accuracy: {100 * correct5 / total_c}%")

precision_5 = precision_score(y_testing_c, predictions5)
recall_5 = recall_score(y_testing_c, predictions5)
f1_5 = f1_score(y_testing_c, predictions5)
print(f"Precision for {type(model5).__name__}:  {round(precision_5, 4)}")
print(f"Recall for {type(model5).__name__}:    {round(recall_5, 4)}")
print(f"F1 Score fir {type(model5).__name__}:  {round(f1_5, 4)}")
print("---------------")

print(f"Results for model {type(model6).__name__}")
print(f"Correct: {correct6}")
print(f"Incorrect: {incorrect6}")
print(f"Accuracy: {100 * correct6 / total_c}%")

precision_6 = precision_score(y_testing_c, predictions6)
recall_6 = recall_score(y_testing_c, predictions6)
f1_6 = f1_score(y_testing_c, predictions6)
print(f"Precision for {type(model6).__name__}:  {round(precision_6, 4)}")
print(f"Recall for {type(model6).__name__}:    {round(recall_6, 4)}")
print(f"F1 Score fir {type(model6).__name__}:  {round(f1_6, 4)}")
print("---------------")

data_final = X_testing_c.copy()
data_final["real_values"] = y_testing_c
data_final["predicted_values"] = predictions4

data_missed = data_final[data_final["real_values"] != data_final["predicted_values"]]
print(data_missed)

cm_model = confusion_matrix(y_testing_c, predictions4)
print("confusion matrix:")
print(cm_model)

disp = ConfusionMatrixDisplay(confusion_matrix=cm_model)
disp.plot()
plt.title(f"confusion matrix - {type(model4).__name__}")
plt.savefig("classification_confusion_matrix.png")
plt.close()

acc4 = correct4 / total_c
acc5 = correct5 / total_c
acc6 = correct6 / total_c
plt.bar([type(model4).__name__, type(model5).__name__, type(model6).__name__], [acc4, acc5, acc6])
plt.ylabel("accuracy")
plt.title("classification models accuracy comparison")
plt.savefig("classification_accuracy.png")
plt.close()
