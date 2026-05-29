from django.db import models
from django.utils import timezone
import uuid
import secrets


class users(models.Model):
    id = models.AutoField(primary_key=True)
    username = models.CharField(max_length=50)
    email = models.CharField(max_length=100)
    password = models.CharField(max_length=50)
    role = models.CharField(max_length=25)

class adhd_records(models.Model):
    name = models.CharField(max_length=100)
    age = models.IntegerField()
    score = models.FloatField()
    date = models.DateTimeField(default=timezone.now)
    user = models.CharField(max_length=50)
    
    class Meta:
        ordering = ['-date']
        verbose_name = "ADHD Record"
        verbose_name_plural = "ADHD Records"
    
    def __str__(self):
        return f"{self.name} (Age: {self.age}) - Score: {self.score:.1f}"


class autism_records(models.Model):
    name = models.CharField(max_length=100)
    age = models.IntegerField()
    gender = models.CharField(max_length=10)
    jundice = models.CharField(max_length=10)
    austim = models.CharField(max_length=10)
    
    # Behavioral scores from camera analysis
    a1_score = models.IntegerField(default=0)
    a2_score = models.IntegerField(default=0)
    a3_score = models.IntegerField(default=0)
    
    # Machine learning prediction
    prediction = models.CharField(max_length=50)
    severity = models.CharField(max_length=20)
    
    date = models.DateTimeField(default=timezone.now)
    user = models.CharField(max_length=50)
    
    
    class Meta:
        ordering = ['-date']
        verbose_name = "Autism Record"
        verbose_name_plural = "Autism Records"
    
    def __str__(self):
        return f"{self.name} (Age: {self.age}) - {self.severity}"
    


# Add to existing models.py
class dyslexia_records(models.Model):
    name = models.CharField(max_length=100)
    age = models.IntegerField()
    
    # Test data
    original_text = models.TextField()
    user_text = models.TextField()
    time_taken = models.FloatField()  # in seconds
    
    # Analysis results
    spelling_errors = models.IntegerField(default=0)
    phonetic_confusions = models.IntegerField(default=0)
    letter_reversals = models.IntegerField(default=0)
    word_order_errors = models.IntegerField(default=0)
    spacing_errors = models.IntegerField(default=0)
    
    # Scores
    irregularity_score = models.FloatField()
    severity = models.CharField(max_length=50)
    
    date = models.DateTimeField(default=timezone.now)
    user = models.CharField(max_length=50)
    
    
    class Meta:
        ordering = ['-date']
        verbose_name = "Dyslexia Record"
        verbose_name_plural = "Dyslexia Records"
    
    def __str__(self):
        return f"{self.name} (Age: {self.age}) - Score: {self.irregularity_score:.1f} - {self.severity}"


class EmailToken(models.Model):
    """Token for accessing reports via email links without login"""
    token = models.CharField(max_length=255, unique=True, default=secrets.token_urlsafe)
    user_email = models.CharField(max_length=100)
    record_type = models.CharField(max_length=20)  # adhd, autism, dyslexia
    record_id = models.IntegerField()
    created_at = models.DateTimeField(auto_now_add=True)
    expires_at = models.DateTimeField()  # 24 hours from creation
    is_used = models.BooleanField(default=False)
    
    def is_valid(self):
        """Check if token is still valid"""
        return not self.is_used and timezone.now() < self.expires_at
    
    def __str__(self):
        return f"{self.record_type}-{self.user_email}-{self.token[:10]}"