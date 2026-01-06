# Save as test_ikomia.py
import sys
import traceback

print("Starting script...")
try:
    print("Attempting to import ikomia...")
    from ikomia.dataprocess.workflow import Workflow
    print("Ikomia imported successfully")
    
    print("Creating Workflow...")
    wf = Workflow()
    print("Adding infer_yolop_v2 task...")
    yolop = wf.add_task(name="infer_yolop_v2", auto_connect=True)
    yolop.set_parameters({"cuda": "True"})  # Explicitly enable CUDA
    print("Adding infer_yolo_v7 task...")
    yolo7 = wf.add_task(name="infer_yolo_v7", auto_connect=True)
    yolo7.set_parameters({"cuda": "True"})  # Enable CUDA for consistency
    print("Ikomia models loaded successfully")
except Exception as e:
    print(f"Error occurred: {e}")
    print("Full traceback:")
    traceback.print_exc(file=sys.stdout)