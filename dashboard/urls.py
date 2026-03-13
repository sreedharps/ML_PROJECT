from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('predict/slr/', views.predict_slr, name='predict_slr'),
    path('predict/mlr/', views.predict_mlr, name='predict_mlr'),
    path('predict/pr/', views.predict_pr, name='predict_pr'),
    path('predict/lr/', views.predict_lr, name='predict_lr'),
    path('predict/knn/', views.predict_knn, name='predict_knn'),
]
