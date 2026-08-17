from rest_framework import serializers
from .models import PredictionLog

class PredictRequestSerializer(serializers.Serializer):
    size         = serializers.FloatField(min_value=100, max_value=20000)
    bhk          = serializers.IntegerField(min_value=1, max_value=6)
    bath         = serializers.IntegerField(min_value=1, max_value=6)
    location     = serializers.CharField(max_length=100)
    area_type    = serializers.CharField(max_length=100, required=False, default='Super built-up Area')
    availability = serializers.CharField(max_length=100, required=False, default='Ready To Move')
    description  = serializers.CharField(max_length=2000, required=False, allow_blank=True, default='')

class PredictionLogSerializer(serializers.ModelSerializer):
    class Meta:
        model  = PredictionLog
        fields = '__all__'
