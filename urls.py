from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('home/', views.home, name='home'),
    path('login_page',views.login_page,name='login_page'),
    path('signup',views.signup,name='signup'),
    path('register_page',views.register_page,name='register_page'),
    path('signin',views.signin,name='signin'),
    path('logout',views.logout,name='logout'),        
    path('dashboard',views.dashboard,name='dashboard'),
    # ADHD URLs
    path('adhd-test/', views.adhd_test, name='adhd_test'),
    path('start_adhd_test/', views.start_adhd_test, name='start_adhd_test'),
    path('process_adhd_frame/', views.process_adhd_frame, name='process_adhd_frame'),
    path('get_adhd_results/', views.get_adhd_results, name='get_adhd_results'),
    path('reset_adhd_test/', views.reset_adhd_test, name='reset_adhd_test'),
     # Autism URLs
    path('autism-test/', views.autism_test, name='autism-test'),
    path('start_autism_test/', views.start_autism_test, name='start_autism_test'),
    path('process_autism_frame/', views.process_autism_frame, name='process_autism_frame'),
    path('get_autism_results/', views.get_autism_results, name='get_autism_results'),
    path('reset_autism_test/', views.reset_autism_test, name='reset_autism_test'),
    # Dyslexia URLs
    path('dyslexia_test/', views.dyslexia_test, name='dyslexia_test'),
    path('start_dyslexia_test/', views.start_dyslexia_test, name='start_dyslexia_test'),
    path('process_dyslexia_test/', views.process_dyslexia_test, name='process_dyslexia_test'),
    path('reports/', views.reports, name='reports'),
]