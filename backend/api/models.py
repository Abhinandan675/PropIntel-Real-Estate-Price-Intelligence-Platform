from django.db import models

class PredictionLog(models.Model):
    """Logs every prediction made through the API."""
    location        = models.CharField(max_length=100)
    size            = models.FloatField()
    bhk             = models.IntegerField()
    bath            = models.IntegerField()
    area_type       = models.CharField(max_length=100)
    availability    = models.CharField(max_length=100)
    description     = models.TextField(blank=True, default='')
    predicted_price = models.FloatField()
    price_range     = models.CharField(max_length=50)
    neighbourhood_tier = models.CharField(max_length=50)
    listing_sentiment  = models.CharField(max_length=20)
    created_at      = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.location} | {self.bhk}BHK | ₹{self.predicted_price/100000:.1f}L"
