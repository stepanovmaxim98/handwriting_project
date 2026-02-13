from django import forms
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.models import User
from .models import RecognizedText


class RegistrationForm(UserCreationForm):
    email = forms.EmailField(required=True)

    class Meta:
        model = User
        fields = ["username", "email", "password1", "password2"]


class ImageUploadForm(forms.ModelForm):
    class Meta:
        model = RecognizedText
        fields = ["original_image"]
        widgets = {
            "original_image": forms.FileInput(
                attrs={"accept": "image/*", "class": "form-control"}
            )
        }


class TextEditForm(forms.ModelForm):
    class Meta:
        model = RecognizedText
        fields = ["corrected_text"]
        widgets = {
            "corrected_text": forms.Textarea(
                attrs={
                    "rows": 5,
                    "class": "form-control",
                    "placeholder": "Отредактируйте распознанный текст здесь...",
                }
            )
        }
