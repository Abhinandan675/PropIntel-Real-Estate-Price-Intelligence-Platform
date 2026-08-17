import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from .serializers import PredictRequestSerializer, PredictionLogSerializer
from .models import PredictionLog
import ml_service


class PredictPriceView(APIView):
    """
    POST /api/predict/
    Body: { size, bhk, bath, location, area_type, availability, description }
    Returns: price prediction + SHAP values + similar properties
    """
    def post(self, request):
        serializer = PredictRequestSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(
                {'error': 'Invalid input', 'details': serializer.errors},
                status=status.HTTP_400_BAD_REQUEST
            )

        data   = serializer.validated_data
        result = ml_service.predict_price(data)

        # Log the prediction
        PredictionLog.objects.create(
            location           = data['location'],
            size               = data['size'],
            bhk                = data['bhk'],
            bath               = data['bath'],
            area_type          = data['area_type'],
            availability       = data['availability'],
            description        = data['description'],
            predicted_price    = result['predicted_price'],
            price_range        = result['price_range'],
            neighbourhood_tier = result['neighbourhood_tier'],
            listing_sentiment  = result['listing_sentiment'],
        )

        return Response(result, status=status.HTTP_200_OK)


class MarketStatsView(APIView):
    """
    GET /api/market-stats/
    Returns market overview: price trends, location averages, BHK distribution
    """
    def get(self, request):
        stats = ml_service.get_market_stats()
        return Response(stats, status=status.HTTP_200_OK)


class LocationsView(APIView):
    """
    GET /api/locations/
    Returns list of available locations
    """
    def get(self, request):
        return Response({
            'locations':  ml_service.get_locations(),
            'area_types': ml_service.get_area_types(),
        }, status=status.HTTP_200_OK)


class PredictionHistoryView(APIView):
    """
    GET /api/history/
    Returns last 20 predictions made through the app
    """
    def get(self, request):
        logs       = PredictionLog.objects.all()[:20]
        serializer = PredictionLogSerializer(logs, many=True)
        return Response(serializer.data, status=status.HTTP_200_OK)


class HealthCheckView(APIView):
    """
    GET /api/health/
    Simple health check endpoint
    """
    def get(self, request):
        return Response({'status': 'ok', 'service': 'PropIntel API'})
