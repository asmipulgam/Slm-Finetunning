"""Usage: python merge.py <starting model> <adapter folder> <output folder>"""
import sys,torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import PeftModel
b,a,o=sys.argv[1:]
m=PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(b,dtype=torch.float32),a).merge_and_unload().half()
m.save_pretrained(o,safe_serialization=True); AutoTokenizer.from_pretrained(b).save_pretrained(o)
