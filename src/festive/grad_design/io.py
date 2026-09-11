import numpy as np
from pathlib import Path
from loguru import logger

SINK_ID = None
OUTPUT_DIR = None

def setup_output(data_dir: Path, args):
    """
    Set up the output directory for logging and data processing.

    Parameters
    ----------
    data_dir : Path
        The directory to save the output to.
    args :
        The data processing arguments to log. Must have parameter 'save'.

    Returns
    -------
    Path
        The output directory.
    """
    global SINK_ID, OUTPUT_DIR

    if args.save:
        data_dir.mkdir(parents=True, exist_ok=True)

        out_log = data_dir / 'log.txt'
        if out_log.exists():
            out_log.unlink()
        
        SINK_ID = logger.add(out_log)
    
        OUTPUT_DIR = data_dir

    if args.verbose:
        logger.info("Arguments for data processing:")
        logger.info(args)

    return data_dir

def remove_output():
    """
    Remove the output directory.
    """
    global SINK_ID, OUTPUT_DIR

    if SINK_ID is not None:
        logger.remove(SINK_ID)
    SINK_ID = None
    OUTPUT_DIR = None

def save_waveform_to_cpp(array, array_name, fname=None, clear=False):
    """
    Append an array to a C++ header file. The array will be saved as a 1D array.

    Parameters
    ----------
    array_name : str
        The name of the array in the C++ file.
    array : np.ndarray
        The array to save.
    fname : Path
        The name of the file to save the array to.
        If not provided, uses OUTPUT_DIR/cpp_waveforms.txt.
    """
    global OUTPUT_DIR

    if fname is None:
        if OUTPUT_DIR is None:
            raise ValueError("Please run setup_output first.")
        
        fname = OUTPUT_DIR / "cpp_waveforms.txt"

    if clear:
        if fname.exists():
            fname.unlink()

    if isinstance(array.flatten()[0].item(), int):
        array_type = "int"
    else:
        array_type = "float"

    header = f'{array_type} {array_name}[{len(array)}] = {{'
    footer = '};\n'

    # build string
    out_str = header 
    array = array.flatten()
    N = len(array)
    for val in array:
        if array_type == "int":
            out_str += f"{val},"
        else:
            valst = f"{val:0.6f}"
            # remove up to 3 trailing zeros
            for d in range(5):
                if valst[-1] == '0':
                    valst = valst[:-1]
            
            out_str += f"{valst},"
    out_str = out_str[:-1] + footer

    # append out_str data to fname
    with open(fname, 'a') as f:
        f.write(out_str)

    return 
