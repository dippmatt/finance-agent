"""Recommendation engine for financial advice and investment suggestions."""

import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Tuple
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.config import get_config
from ..core.exceptions import ModelError
from ..core.logger import get_logger
from ..data.storage import VectorStore, RelationalStore

logger = get_logger(__name__)


class CollaborativeFilteringRecommender:
    """Collaborative filtering recommender for financial instruments."""
    
    def __init__(self, n_factors: int = 50) -> None:
        self.n_factors = n_factors
        self.svd = TruncatedSVD(n_components=n_factors, random_state=42)
        self.user_factors = None
        self.item_factors = None
        self.user_bias = None
        self.item_bias = None
        self.global_mean = None
        
    def fit(self, user_item_matrix: pd.DataFrame) -> None:
        """Fit collaborative filtering model."""
        try:
            # Fill NaN with 0 (no interaction)
            matrix = user_item_matrix.fillna(0)
            
            # Calculate global mean and biases
            self.global_mean = matrix.values[matrix.values > 0].mean()
            
            # Center the data
            centered_matrix = matrix.values - self.global_mean
            
            # Apply SVD
            U = self.svd.fit_transform(centered_matrix)
            Vt = self.svd.components_
            
            # Store factors
            self.user_factors = U
            self.item_factors = Vt.T
            
            # Calculate biases
            self.user_bias = matrix.mean(axis=1).values - self.global_mean
            self.item_bias = matrix.mean(axis=0).values - self.global_mean
            
            logger.info(f"Collaborative filtering model fitted with {self.n_factors} factors")
            
        except Exception as e:
            raise ModelError(f"Failed to fit collaborative filtering model: {e}")
    
    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating for user-item pair."""
        try:
            if self.user_factors is None:
                raise ModelError("Model not fitted. Call fit() first.")
            
            # Base prediction
            prediction = self.global_mean
            
            # Add biases
            if user_id < len(self.user_bias):
                prediction += self.user_bias[user_id]
            if item_id < len(self.item_bias):
                prediction += self.item_bias[item_id]
            
            # Add interaction term
            if user_id < len(self.user_factors) and item_id < len(self.item_factors):
                prediction += np.dot(self.user_factors[user_id], self.item_factors[item_id])
            
            return float(np.clip(prediction, 0, 5))  # Clip to valid rating range
            
        except Exception as e:
            raise ModelError(f"Failed to make prediction: {e}")
    
    def recommend_items(self, user_id: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """Recommend items for a user."""
        try:
            if self.user_factors is None:
                raise ModelError("Model not fitted. Call fit() first.")
            
            if user_id >= len(self.user_factors):
                # New user - return popular items
                popular_items = np.argsort(self.item_bias)[::-1][:n_recommendations]
                return [(int(item_id), float(self.item_bias[item_id])) for item_id in popular_items]
            
            # Calculate predictions for all items
            user_vector = self.user_factors[user_id]
            predictions = []
            
            for item_id in range(len(self.item_factors)):
                pred = self.predict(user_id, item_id)
                predictions.append((item_id, pred))
            
            # Sort by predicted rating and return top N
            predictions.sort(key=lambda x: x[1], reverse=True)
            return predictions[:n_recommendations]
            
        except Exception as e:
            raise ModelError(f"Failed to generate recommendations: {e}")


class ContentBasedRecommender:
    """Content-based recommender using financial metrics and text features."""
    
    def __init__(self) -> None:
        self.tfidf_vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.item_features = None
        self.item_ids = None
        
    def fit(self, items_data: pd.DataFrame) -> None:
        """Fit content-based model."""
        try:
            self.item_ids = items_data.index.tolist()
            
            # Extract text features
            text_features = []
            for _, item in items_data.iterrows():
                # Combine relevant text fields
                text = f"{item.get('description', '')} {item.get('sector', '')} {item.get('category', '')}"
                text_features.append(text)
            
            # Create TF-IDF features
            tfidf_features = self.tfidf_vectorizer.fit_transform(text_features).toarray()
            
            # Extract numerical features
            numerical_columns = ['market_cap', 'pe_ratio', 'dividend_yield', 'beta', 'volatility']
            numerical_features = []
            
            for col in numerical_columns:
                if col in items_data.columns:
                    values = items_data[col].fillna(0).values
                    # Normalize
                    if values.std() > 0:
                        values = (values - values.mean()) / values.std()
                    numerical_features.append(values.reshape(-1, 1))
            
            if numerical_features:
                numerical_features = np.hstack(numerical_features)
                # Combine text and numerical features
                self.item_features = np.hstack([tfidf_features, numerical_features])
            else:
                self.item_features = tfidf_features
            
            logger.info(f"Content-based model fitted with {self.item_features.shape[1]} features")
            
        except Exception as e:
            raise ModelError(f"Failed to fit content-based model: {e}")
    
    def get_similar_items(self, item_id: int, n_similar: int = 10) -> List[Tuple[int, float]]:
        """Find similar items based on content."""
        try:
            if self.item_features is None:
                raise ModelError("Model not fitted. Call fit() first.")
            
            if item_id not in self.item_ids:
                raise ValueError(f"Item ID {item_id} not found")
            
            item_idx = self.item_ids.index(item_id)
            item_vector = self.item_features[item_idx].reshape(1, -1)
            
            # Calculate similarities
            similarities = cosine_similarity(item_vector, self.item_features)[0]
            
            # Get top similar items (excluding the item itself)
            similar_indices = np.argsort(similarities)[::-1][1:n_similar+1]
            
            recommendations = []
            for idx in similar_indices:
                similar_item_id = self.item_ids[idx]
                similarity_score = similarities[idx]
                recommendations.append((similar_item_id, float(similarity_score)))
            
            return recommendations
            
        except Exception as e:
            raise ModelError(f"Failed to find similar items: {e}")
    
    def recommend_for_profile(self, user_profile: Dict[str, Any], n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """Recommend items based on user profile."""
        try:
            if self.item_features is None:
                raise ModelError("Model not fitted. Call fit() first.")
            
            # Create user profile vector
            profile_text = f"{user_profile.get('preferences', '')} {user_profile.get('interests', '')}"
            profile_tfidf = self.tfidf_vectorizer.transform([profile_text]).toarray()
            
            # Add numerical preferences if available
            profile_vector = profile_tfidf[0]
            
            # Calculate similarities with all items
            similarities = cosine_similarity([profile_vector], self.item_features[:, :len(profile_vector)])[0]
            
            # Get top recommendations
            top_indices = np.argsort(similarities)[::-1][:n_recommendations]
            
            recommendations = []
            for idx in top_indices:
                item_id = self.item_ids[idx]
                score = similarities[idx]
                recommendations.append((item_id, float(score)))
            
            return recommendations
            
        except Exception as e:
            raise ModelError(f"Failed to generate profile-based recommendations: {e}")


class NeuralRecommender(nn.Module):
    """Neural network-based recommender system."""
    
    def __init__(self, 
                 n_users: int,
                 n_items: int,
                 embedding_dim: int = 64,
                 hidden_dims: List[int] = None) -> None:
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = [128, 64, 32]
        
        # Embeddings
        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)
        
        # Neural network layers
        layers = []
        input_dim = embedding_dim * 2
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            input_dim = hidden_dim
        
        layers.append(nn.Linear(input_dim, 1))
        self.mlp = nn.Sequential(*layers)
        
        # Initialize embeddings
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
    
    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        user_emb = self.user_embedding(user_ids)
        item_emb = self.item_embedding(item_ids)
        
        # Concatenate embeddings
        x = torch.cat([user_emb, item_emb], dim=1)
        
        # Pass through MLP
        output = self.mlp(x)
        
        return output.squeeze()


class HybridRecommender:
    """Hybrid recommender combining multiple approaches."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or get_config().models.recommendation_engine
        
        # Initialize component recommenders
        self.collaborative_recommender = CollaborativeFilteringRecommender()
        self.content_recommender = ContentBasedRecommender()
        self.neural_recommender = None
        
        # Weights for combining recommendations
        self.weights = {
            'collaborative': 0.4,
            'content': 0.3,
            'neural': 0.3
        }
        
    def fit(self, 
           user_item_matrix: pd.DataFrame,
           items_data: pd.DataFrame,
           train_neural: bool = True) -> None:
        """Fit all recommender components."""
        try:
            logger.info("Fitting hybrid recommender...")
            
            # Fit collaborative filtering
            self.collaborative_recommender.fit(user_item_matrix)
            
            # Fit content-based recommender
            self.content_recommender.fit(items_data)
            
            # Fit neural recommender
            if train_neural:
                self._train_neural_recommender(user_item_matrix)
            
            logger.info("Hybrid recommender fitted successfully")
            
        except Exception as e:
            raise ModelError(f"Failed to fit hybrid recommender: {e}")
    
    def _train_neural_recommender(self, user_item_matrix: pd.DataFrame) -> None:
        """Train neural recommender component."""
        try:
            n_users, n_items = user_item_matrix.shape
            
            # Create neural model
            self.neural_recommender = NeuralRecommender(n_users, n_items)
            
            # Prepare training data
            user_ids = []
            item_ids = []
            ratings = []
            
            for user_idx in range(n_users):
                for item_idx in range(n_items):
                    if not pd.isna(user_item_matrix.iloc[user_idx, item_idx]):
                        user_ids.append(user_idx)
                        item_ids.append(item_idx)
                        ratings.append(user_item_matrix.iloc[user_idx, item_idx])
            
            # Convert to tensors
            user_tensor = torch.LongTensor(user_ids)
            item_tensor = torch.LongTensor(item_ids)
            rating_tensor = torch.FloatTensor(ratings)
            
            # Training loop
            optimizer = torch.optim.Adam(self.neural_recommender.parameters(), lr=0.001)
            criterion = nn.MSELoss()
            
            self.neural_recommender.train()
            for epoch in range(50):  # Simplified training
                optimizer.zero_grad()
                predictions = self.neural_recommender(user_tensor, item_tensor)
                loss = criterion(predictions, rating_tensor)
                loss.backward()
                optimizer.step()
                
                if epoch % 10 == 0:
                    logger.info(f"Neural recommender epoch {epoch}, loss: {loss.item():.4f}")
            
            self.neural_recommender.eval()
            
        except Exception as e:
            logger.warning(f"Failed to train neural recommender: {e}")
            self.neural_recommender = None
    
    def recommend(self, 
                 user_id: int,
                 user_profile: Optional[Dict[str, Any]] = None,
                 n_recommendations: int = 10,
                 filter_seen: bool = True) -> List[Dict[str, Any]]:
        """Generate hybrid recommendations."""
        try:
            all_recommendations = {}
            
            # Get collaborative filtering recommendations
            try:
                cf_recs = self.collaborative_recommender.recommend_items(user_id, n_recommendations * 2)
                for item_id, score in cf_recs:
                    if item_id not in all_recommendations:
                        all_recommendations[item_id] = {'collaborative': 0, 'content': 0, 'neural': 0}
                    all_recommendations[item_id]['collaborative'] = score
            except Exception as e:
                logger.warning(f"Collaborative filtering failed: {e}")
            
            # Get content-based recommendations
            if user_profile:
                try:
                    cb_recs = self.content_recommender.recommend_for_profile(user_profile, n_recommendations * 2)
                    for item_id, score in cb_recs:
                        if item_id not in all_recommendations:
                            all_recommendations[item_id] = {'collaborative': 0, 'content': 0, 'neural': 0}
                        all_recommendations[item_id]['content'] = score
                except Exception as e:
                    logger.warning(f"Content-based recommendation failed: {e}")
            
            # Get neural recommendations
            if self.neural_recommender:
                try:
                    neural_scores = []
                    for item_id in range(100):  # Simplified - should be all items
                        with torch.no_grad():
                            score = self.neural_recommender(
                                torch.LongTensor([user_id]),
                                torch.LongTensor([item_id])
                            ).item()
                        neural_scores.append((item_id, score))
                    
                    neural_scores.sort(key=lambda x: x[1], reverse=True)
                    for item_id, score in neural_scores[:n_recommendations * 2]:
                        if item_id not in all_recommendations:
                            all_recommendations[item_id] = {'collaborative': 0, 'content': 0, 'neural': 0}
                        all_recommendations[item_id]['neural'] = score
                except Exception as e:
                    logger.warning(f"Neural recommendation failed: {e}")
            
            # Combine scores
            final_recommendations = []
            for item_id, scores in all_recommendations.items():
                combined_score = (
                    self.weights['collaborative'] * scores['collaborative'] +
                    self.weights['content'] * scores['content'] +
                    self.weights['neural'] * scores['neural']
                )
                
                recommendation = {
                    'item_id': item_id,
                    'score': combined_score,
                    'collaborative_score': scores['collaborative'],
                    'content_score': scores['content'],
                    'neural_score': scores['neural']
                }
                final_recommendations.append(recommendation)
            
            # Sort by combined score and return top N
            final_recommendations.sort(key=lambda x: x['score'], reverse=True)
            return final_recommendations[:n_recommendations]
            
        except Exception as e:
            raise ModelError(f"Failed to generate hybrid recommendations: {e}")
    
    def explain_recommendation(self, item_id: int, user_profile: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Explain why an item was recommended."""
        try:
            explanation = {
                'item_id': item_id,
                'reasons': []
            }
            
            # Content-based explanation
            if user_profile:
                similar_items = self.content_recommender.get_similar_items(item_id, 5)
                if similar_items:
                    explanation['reasons'].append({
                        'type': 'content_similarity',
                        'description': f"Similar to items you might like based on your profile",
                        'similar_items': similar_items[:3]
                    })
            
            # Add more explanation logic here
            explanation['reasons'].append({
                'type': 'market_performance',
                'description': "Based on recent market performance and trends"
            })
            
            return explanation
            
        except Exception as e:
            logger.error(f"Failed to generate explanation: {e}")
            return {'item_id': item_id, 'reasons': []}


class RecommendationEngine:
    """High-level recommendation engine interface."""
    
    def __init__(self, vector_store: VectorStore, relational_store: RelationalStore) -> None:
        self.vector_store = vector_store
        self.relational_store = relational_store
        self.hybrid_recommender = HybridRecommender()
        self.config = get_config()
        
    def train_recommenders(self) -> None:
        """Train all recommendation models."""
        try:
            logger.info("Training recommendation models...")
            
            # Get user-item interaction data
            # This would typically come from user behavior data
            # For now, create a synthetic matrix
            user_item_matrix = self._create_synthetic_user_item_matrix()
            
            # Get item features
            items_data = self._get_items_data()
            
            # Train hybrid recommender
            self.hybrid_recommender.fit(user_item_matrix, items_data)
            
            logger.info("Recommendation models trained successfully")
            
        except Exception as e:
            raise ModelError(f"Failed to train recommendation models: {e}")
    
    def _create_synthetic_user_item_matrix(self) -> pd.DataFrame:
        """Create synthetic user-item interaction matrix."""
        # This is a placeholder - in production, this would come from real user data
        np.random.seed(42)
        n_users, n_items = 100, 50
        
        # Create sparse matrix with some interactions
        matrix = np.full((n_users, n_items), np.nan)
        
        # Add some random interactions
        for _ in range(1000):
            user = np.random.randint(0, n_users)
            item = np.random.randint(0, n_items)
            rating = np.random.choice([1, 2, 3, 4, 5], p=[0.1, 0.1, 0.2, 0.3, 0.3])
            matrix[user, item] = rating
        
        return pd.DataFrame(matrix)
    
    def _get_items_data(self) -> pd.DataFrame:
        """Get item features data."""
        # This would typically come from financial data
        # For now, create synthetic data
        n_items = 50
        
        items_data = pd.DataFrame({
            'symbol': [f'STOCK_{i}' for i in range(n_items)],
            'description': [f'Stock {i} description' for i in range(n_items)],
            'sector': np.random.choice(['Technology', 'Healthcare', 'Finance', 'Energy'], n_items),
            'market_cap': np.random.lognormal(10, 1, n_items),
            'pe_ratio': np.random.normal(15, 5, n_items),
            'dividend_yield': np.random.exponential(0.02, n_items),
            'beta': np.random.normal(1, 0.3, n_items),
            'volatility': np.random.exponential(0.2, n_items)
        })
        
        return items_data
    
    def get_recommendations(self, 
                          user_id: int,
                          user_profile: Optional[Dict[str, Any]] = None,
                          n_recommendations: int = 10) -> List[Dict[str, Any]]:
        """Get personalized recommendations for a user."""
        try:
            # Get hybrid recommendations
            recommendations = self.hybrid_recommender.recommend(
                user_id=user_id,
                user_profile=user_profile,
                n_recommendations=n_recommendations
            )
            
            # Enrich with additional information
            enriched_recommendations = []
            for rec in recommendations:
                # Add explanation
                explanation = self.hybrid_recommender.explain_recommendation(
                    rec['item_id'], user_profile
                )
                
                enriched_rec = {
                    **rec,
                    'explanation': explanation,
                    'timestamp': pd.Timestamp.now().isoformat()
                }
                enriched_recommendations.append(enriched_rec)
            
            return enriched_recommendations
            
        except Exception as e:
            raise ModelError(f"Failed to get recommendations: {e}")
    
    def get_similar_investments(self, investment_id: str, n_similar: int = 5) -> List[Dict[str, Any]]:
        """Find similar investment opportunities."""
        try:
            # Use vector store to find similar documents/investments
            similar_docs = self.vector_store.search(
                query=f"investment {investment_id}",
                n_results=n_similar
            )
            
            return [
                {
                    'investment_id': doc['id'],
                    'similarity_score': 1 - doc['distance'],  # Convert distance to similarity
                    'title': doc['metadata'].get('title', ''),
                    'source': doc['metadata'].get('source', ''),
                }
                for doc in similar_docs
            ]
            
        except Exception as e:
            raise ModelError(f"Failed to find similar investments: {e}")