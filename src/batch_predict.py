"""
Batch prediction script for processing multiple reviews from files.
Supports CSV and JSON input/output formats.
"""
import pandas as pd
import json
from pathlib import Path
from typing import List, Dict
import argparse
from datetime import datetime

from predict import SentimentPredictor
from utils import logger, save_json

def process_csv(input_file: Path, output_file: Path, 
                text_column: str = 'review',
                model_name: str = 'best_model',
                vectorizer_type: str = 'tfidf') -> pd.DataFrame:
    """
    Process reviews from CSV file and save results.
    
    Args:
        input_file: Path to input CSV file
        output_file: Path to output CSV file
        text_column: Name of column containing text to analyze
        model_name: Model to use for prediction
        vectorizer_type: Vectorizer type
    
    Returns:
        DataFrame with predictions
    """
    logger.info(f"Loading data from {input_file}...")
    df = pd.read_csv(input_file)
    
    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' not found in CSV. Available columns: {list(df.columns)}")
    
    logger.info(f"Processing {len(df)} reviews...")
    predictor = SentimentPredictor(model_name, vectorizer_type)
    
    # Make predictions
    predictions = []
    confidences = []
    
    for idx, text in enumerate(df[text_column], 1):
        if idx % 100 == 0:
            logger.info(f"Processed {idx}/{len(df)} reviews...")
        
        sentiment, confidence = predictor.predict(str(text))
        predictions.append(sentiment)
        confidences.append(confidence)
    
    # Add results to dataframe
    df['predicted_sentiment'] = predictions
    df['confidence'] = confidences
    df['prediction_label'] = df['predicted_sentiment'].map({'Positive': 1, 'Negative': 0})
    
    # Save results
    df.to_csv(output_file, index=False)
    logger.info(f"Results saved to {output_file}")
    
    return df

def process_json(input_file: Path, output_file: Path,
                text_field: str = 'text',
                model_name: str = 'best_model',
                vectorizer_type: str = 'tfidf') -> List[Dict]:
    """
    Process reviews from JSON file and save results.
    
    Args:
        input_file: Path to input JSON file
        output_file: Path to output JSON file
        text_field: Name of field containing text to analyze
        model_name: Model to use for prediction
        vectorizer_type: Vectorizer type
    
    Returns:
        List of dictionaries with predictions
    """
    logger.info(f"Loading data from {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Handle both list of objects and single object
    if isinstance(data, dict):
        data = [data]
    
    logger.info(f"Processing {len(data)} reviews...")
    predictor = SentimentPredictor(model_name, vectorizer_type)
    
    # Make predictions
    results = []
    for idx, item in enumerate(data, 1):
        if idx % 100 == 0:
            logger.info(f"Processed {idx}/{len(data)} reviews...")
        
        if text_field not in item:
            logger.warning(f"Item {idx} missing field '{text_field}', skipping...")
            continue
        
        text = item[text_field]
        detailed_pred = predictor.get_detailed_prediction(text)
        
        # Merge with original item
        result = {**item, **detailed_pred}
        results.append(result)
    
    # Save results
    save_json(results, output_file)
    logger.info(f"Results saved to {output_file}")
    
    return results

def process_text_file(input_file: Path, output_file: Path,
                     model_name: str = 'best_model',
                     vectorizer_type: str = 'tfidf') -> List[Dict]:
    """
    Process reviews from plain text file (one review per line).
    
    Args:
        input_file: Path to input text file
        output_file: Path to output JSON file
        model_name: Model to use for prediction
        vectorizer_type: Vectorizer type
    
    Returns:
        List of dictionaries with predictions
    """
    logger.info(f"Loading data from {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]
    
    logger.info(f"Processing {len(lines)} reviews...")
    predictor = SentimentPredictor(model_name, vectorizer_type)
    
    # Make predictions
    results = []
    for idx, text in enumerate(lines, 1):
        if idx % 100 == 0:
            logger.info(f"Processed {idx}/{len(lines)} reviews...")
        
        detailed_pred = predictor.get_detailed_prediction(text)
        results.append(detailed_pred)
    
    # Save results
    save_json(results, output_file)
    logger.info(f"Results saved to {output_file}")
    
    return results

def generate_summary_report(results: pd.DataFrame or List[Dict], 
                           output_file: Path) -> Dict:
    """
    Generate summary statistics from batch predictions.
    
    Args:
        results: DataFrame or list of prediction results
        output_file: Path to save summary report
    
    Returns:
        Dictionary with summary statistics
    """
    if isinstance(results, pd.DataFrame):
        df = results
    else:
        df = pd.DataFrame(results)
    
    # Calculate statistics
    total = len(df)
    positive_count = (df['sentiment'] == 'Positive').sum() if 'sentiment' in df.columns else (df['predicted_sentiment'] == 'Positive').sum()
    negative_count = total - positive_count
    
    sentiment_col = 'confidence' if 'confidence' in df.columns else 'confidence'
    avg_confidence = df[sentiment_col].mean() if sentiment_col in df.columns else 0
    
    summary = {
        'total_reviews': int(total),
        'positive_count': int(positive_count),
        'negative_count': int(negative_count),
        'positive_percentage': float(positive_count / total * 100),
        'negative_percentage': float(negative_count / total * 100),
        'average_confidence': float(avg_confidence),
        'timestamp': datetime.now().isoformat()
    }
    
    # Save summary
    save_json(summary, output_file)
    
    # Print summary
    print("\n" + "="*70)
    print("BATCH PREDICTION SUMMARY")
    print("="*70)
    print(f"Total Reviews:        {summary['total_reviews']}")
    print(f"Positive:             {summary['positive_count']} ({summary['positive_percentage']:.1f}%)")
    print(f"Negative:             {summary['negative_count']} ({summary['negative_percentage']:.1f}%)")
    print(f"Average Confidence:   {summary['average_confidence']:.2%}")
    print("="*70)
    
    return summary

def main():
    """Main batch processing function."""
    parser = argparse.ArgumentParser(description='Batch sentiment prediction')
    parser.add_argument('input_file', type=str, help='Input file path')
    parser.add_argument('--output', '-o', type=str, help='Output file path (optional)')
    parser.add_argument('--format', '-f', type=str, choices=['csv', 'json', 'txt'], 
                       help='Input file format (auto-detected if not specified)')
    parser.add_argument('--text-column', '-c', type=str, default='review',
                       help='Column/field name containing text (default: review)')
    parser.add_argument('--model', '-m', type=str, default='best_model',
                       help='Model to use (default: best_model)')
    parser.add_argument('--vectorizer', '-v', type=str, default='tfidf',
                       choices=['tfidf', 'bow'], help='Vectorizer type (default: tfidf)')
    
    args = parser.parse_args()
    
    # Prepare paths
    input_path = Path(args.input_file)
    if not input_path.exists():
        print(f"Error: Input file '{input_path}' not found.")
        return
    
    # Auto-detect format
    if args.format:
        file_format = args.format
    else:
        file_format = input_path.suffix[1:].lower()
        if file_format not in ['csv', 'json', 'txt']:
            print(f"Error: Could not detect file format. Please specify with --format")
            return
    
    # Prepare output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path.parent / f"{input_path.stem}_predictions.{file_format}"
    
    # Process based on format
    try:
        if file_format == 'csv':
            results = process_csv(input_path, output_path, args.text_column, 
                                args.model, args.vectorizer)
        elif file_format == 'json':
            results = process_json(input_path, output_path, args.text_column,
                                 args.model, args.vectorizer)
        else:  # txt
            results = process_text_file(input_path, output_path, 
                                      args.model, args.vectorizer)
        
        # Generate summary report
        summary_path = output_path.parent / f"{output_path.stem}_summary.json"
        generate_summary_report(results, summary_path)
        
        print(f"\nProcessing complete!")
        print(f"Results saved to: {output_path}")
        print(f"Summary saved to: {summary_path}")
        
    except Exception as e:
        logger.error(f"Error during batch processing: {e}", exc_info=True)
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
