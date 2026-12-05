from fastapi import FastAPI, HTTPException
from schemes import UserPromt
import joblib

app = FastAPI(title='SyntropyAPI', description='- AI for classification your mail', version='1.0.0')

@app.get('/')
async def root():
    return {'message': 'Welcome to SyntropyAPI!'}

@app.post('/classify')
async def classify(schemes: UserPromt):

    try:
        model = joblib.load(r'src\agents\Quark.joblib')
        vectorizer = joblib.load(r'src\agents\tfidf_vectorizer.joblib')

        text = schemes.message

        vector = vectorizer.transform([text])
        predict = model.predict(vector)[0]
        probability = model.predict_proba(vector)[0].max()

        return {
            'predict': predict,
            'model confidence': probability*100
        }
    
    except:
        return HTTPException(status_code=500, detail='Ops, something went wrong')

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app)