# LAB P1-01 — Scaled Dot-Product Attention (Self-Attention)

Este repositório contém uma implementação do mecanismo de **Scaled Dot-Product Attention**, conforme a equação do paper **“Attention Is All You Need”**:

**Attention(Q, K, V) = softmax((Q · Kᵀ) / √dₖ) · V**

O Softmax é aplicado **linha a linha** na matriz resultante de `Q · Kᵀ`.

## Estrutura do repositório
- `attention.py` — implementação do Scaled Dot-Product Attention (função `scaled_dot_product_attention`)
- `test_attention.py` — script de teste com um caso fixo e testes randomizados
- `requirements.txt` — dependências do projeto

## Requisitos
- Python 3.10+ (recomendado)
- NumPy

## Instalação
No terminal, dentro da pasta do repositório:

```bash
pip install -r requirements.txt