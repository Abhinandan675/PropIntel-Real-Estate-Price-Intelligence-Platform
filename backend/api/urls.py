from django.urls import path
from .views import (
    PredictPriceView,
    MarketStatsView,
    LocationsView,
    PredictionHistoryView,
    HealthCheckView,
)

urlpatterns = [
    path('predict/',      PredictPriceView.as_view(),       name='predict'),
    path('market-stats/', MarketStatsView.as_view(),         name='market-stats'),
    path('locations/',    LocationsView.as_view(),           name='locations'),
    path('history/',      PredictionHistoryView.as_view(),   name='history'),
    path('health/',       HealthCheckView.as_view(),         name='health'),
]
