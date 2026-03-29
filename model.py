from sklearn.model_selection import train_test_split 
from sklearn.metrics import accuracy_score , classification_report , r2_score , mean_absolute_error
from sklearn.linear_model import LinearRegression 
import pandas

df = pandas.read_csv("tesla_dataset.csv")
df['date'] = df['date'].str.replace('-', '')
df['date'] = pandas.to_numeric(df['date'])
model = LinearRegression()
x , y = df , df["next_day_close"]
x = x.drop('next_day_close', axis=1)
x = x.drop('close' , axis=1)

x_train , x_test , y_train , y_test = train_test_split(x, y , train_size=0.2 , random_state=42)
model.fit(x_train , y_train)

y_predict = model.predict(x_test)


r2 = r2_score(y_test, y_predict)
print(f"R2 score : {r2}")



MAE = mean_absolute_error(y_test , y_predict)
print(f"mean absolute error : {MAE}")