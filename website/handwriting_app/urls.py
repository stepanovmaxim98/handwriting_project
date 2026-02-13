from django.urls import path
from django.contrib.auth import views as auth_views
from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path('register/', views.register_view, name='register'),
    path('login/', auth_views.LoginView.as_view(template_name='handwriting_app/login.html'), name='login'),
    path("dashboard/", views.dashboard_view, name="dashboard"),
    path("edit/<int:text_id>/", views.edit_text_view, name="edit_text"),
    path("delete/<int:text_id>/", views.delete_text_view, name="delete_text"),
    path("logout/", views.logout_view, name="logout"),
]
