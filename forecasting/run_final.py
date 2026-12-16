"""Run the verified quarter-hour training pipeline, then make publication figures."""
import sys, subprocess, tempfile
from pathlib import Path
def main():
    args=sys.argv[1:]
    if '-h' in args or '--help' in args:
        subprocess.run([sys.executable,str(Path(__file__).with_name('run_15min.py')),'--help'],check=True)
        return
    out=None
    for i,a in enumerate(args):
        if a=='--out-dir':out=Path(args[i+1])
        elif a.startswith('--out-dir='):out=Path(a.split('=',1)[1])
    if out is None:
        out=Path(tempfile.mkdtemp(prefix='quarter_forecast_',dir=Path.cwd()))
        args+=['--out-dir',str(out)]
    here=Path(__file__).resolve().parent
    subprocess.run([sys.executable,'-u',str(here/'run_15min.py'),*args],check=True)
    subprocess.run([sys.executable,'-u',str(here/'plot_final_forecasts.py'),str(out)],check=True)
    print('FINAL PIPELINE COMPLETE:',out.resolve(),flush=True)
if __name__=='__main__':main()
