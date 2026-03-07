# Hate-Speech-Detection-Using-Small-Language-Model
Project Overview

This project builds an efficient hate speech detection system using small language models (SLMs) combined with modern model optimization techniques such as LoRA fine-tuning, 4-bit quantization, and knowledge distillation. The goal is to create a lightweight yet accurate NLP model capable of detecting toxic or hateful language while reducing computational cost and memory requirements compared to large language models. The system leverages TinyLLaMA as the student model and Qwen as the teacher model to transfer knowledge through distillation, allowing the smaller model to achieve strong performance.

Key Technologies Used
1. TinyLLaMA (Student Model)- TinyLLaMA is a compact transformer-based language model designed to provide strong performance with fewer parameters.

Advantages:
Faster inference
Lower GPU memory usage
Suitable for edge or real-time applications
In this project, TinyLLaMA acts as the main classifier for hate speech detection.

2. Qwen Model (Teacher Model)- Qwen is a larger and more powerful language model used as a teacher model during knowledge distillation.
The teacher model:
Produces high-quality predictions
Guides the smaller model during training
Helps transfer deeper semantic understanding
This process improves the performance of the smaller model.

Knowledge Distillation: 
Dataset
   ↓
Teacher Model (Qwen)
   ↓
Soft Predictions / Labels
   ↓
Student Model (TinyLLaMA)
   ↓
Final Lightweight Model

LoRA Fine-Tuning : LoRA (Low-Rank Adaptation) is a parameter-efficient fine-tuning technique. Instead of updating all model parameters, LoRA: freezes the original model weights, inserts small trainable low-rank matrices and updates only those small parameters. 

Project Pipeline
Text Dataset
   ↓
Text Preprocessing
   ↓
Tokenization
   ↓
Teacher Model (Qwen)
   ↓
Knowledge Distillation
   ↓
Student Model (TinyLLaMA)
   ↓
LoRA Fine-Tuning
   ↓
4-bit Quantization
   ↓
Hate Speech Classification


