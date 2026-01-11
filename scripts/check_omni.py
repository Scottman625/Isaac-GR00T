import importlib.util
spec = importlib.util.find_spec('omni.isaac')
if spec is None:
    print('OMNI_AVAILABLE=False')
else:
    print('OMNI_AVAILABLE=True')
    
# Also try basic import to show error if any
try:
    import omni
    import omni.isaac
    print('OMNI_IMPORT_OK')
except Exception as e:
    print('OMNI_IMPORT_ERROR:', type(e).__name__, str(e))
