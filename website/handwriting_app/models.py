from django.db import models
from django.contrib.auth.models import User
from django.utils import timezone


class RecognizedText(models.Model):
    """
    Модель для хранения распознанного текста
    """

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="texts")
    original_image = models.ImageField(upload_to="uploads/%Y/%m/%d/")
    recognized_text = models.TextField()
    corrected_text = models.TextField(blank=True, null=True)
    created_at = models.DateTimeField(default=timezone.now)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"Text by {self.user.username} at {self.created_at}"

    def save(self, *args, **kwargs):
        # При первом сохранении corrected_text равно recognized_text
        if not self.corrected_text:
            self.corrected_text = self.recognized_text
        super().save(*args, **kwargs)
