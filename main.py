from src.ai_impact_on_health_prediction_model.data_ingestion import data_loader
from src.ai_impact_on_health_prediction_model.data_preprocessing import processing
from src.ai_impact_on_health_prediction_model.model_building import model_build

def main():
    
    df = data_loader()
    print(df.shape)
    
    X_train,X_test,y_train,y_test = processing(df)
    print(y_train.value_counts())
    
    score = model_build(X_train,X_test,y_train,y_test)
    print(score)
    
main()