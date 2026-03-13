from django.shortcuts import render
import pickle
import os
import pandas as pd
from django.conf import settings

# Load Models
MODEL_DIR = os.path.join(settings.BASE_DIR, 'models')

def load_model(filename):
    with open(os.path.join(MODEL_DIR, filename), 'rb') as f:
        return pickle.load(f)

mlr_model = load_model('mlr_model.pkl')
slr_model = load_model('slr_model.pkl')
pr_model = load_model('pr_model.pkl')
pr_poly = load_model('pr_poly.pkl')
lr_model = load_model('lr_model.pkl')
knn_model = load_model('knn_model.pkl')

def home(request):
    return render(request, 'dashboard/home.html')

def predict_slr(request):
    prediction = None
    if request.method == 'POST':
        days = float(request.POST.get('days', 0))
        prediction = slr_model.predict(pd.DataFrame({'Days': [days]}))[0]
    return render(request, 'dashboard/predict_slr.html', {'prediction': prediction})

def predict_mlr(request):
    prediction = None
    if request.method == 'POST':
        area = float(request.POST.get('area', 0))
        bedrooms = float(request.POST.get('bedrooms', 0))
        age = float(request.POST.get('age', 0))
        prediction = mlr_model.predict(pd.DataFrame({'Area': [area], 'Bedrooms': [bedrooms], 'Age': [age]}))[0]
    return render(request, 'dashboard/predict_mlr.html', {'prediction': prediction})

def predict_pr(request):
    prediction = None
    if request.method == 'POST':
        car_age = float(request.POST.get('car_age', 0))
        poly_features = pr_poly.transform(pd.DataFrame({'Car_Age': [car_age]}))
        prediction = pr_model.predict(poly_features)[0]
    return render(request, 'dashboard/predict_pr.html', {'prediction': prediction})

def predict_lr(request):
    prediction_text = None
    if request.method == 'POST':
        cgpa = float(request.POST.get('cgpa', 0))
        internship = float(request.POST.get('internship', 0))
        projects = float(request.POST.get('projects', 0))
        communication = float(request.POST.get('communication', 0))
        
        prediction = lr_model.predict(pd.DataFrame({
            'CGPA': [cgpa], 
            'Internship': [internship], 
            'Projects': [projects], 
            'Communication': [communication]
        }))[0]
        prediction_text = "Placed" if prediction == 1 else "Not Placed"
    return render(request, 'dashboard/predict_lr.html', {'prediction': prediction_text})

def predict_knn(request):
    prediction_text = None
    if request.method == 'POST':
        study_hours = float(request.POST.get('study_hours', 0))
        attendance = float(request.POST.get('attendance', 0))
        assignment = float(request.POST.get('assignment', 0))
        internal_marks = float(request.POST.get('internal_marks', 0))
        
        prediction = knn_model.predict(pd.DataFrame({
            'StudyHours': [study_hours], 
            'Attendance': [attendance], 
            'Assignment': [assignment], 
            'InternalMarks': [internal_marks]
        }))[0]
        prediction_text = "Pass" if prediction == 1 else "Fail"
    return render(request, 'dashboard/predict_knn.html', {'prediction': prediction_text})
