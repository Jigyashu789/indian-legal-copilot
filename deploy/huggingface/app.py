# Hugging Face Space entry point: fetch the GitHub repo, then run its Gradio app.
import io, pathlib, sys, tarfile, urllib.request

URL = "https://codeload.github.com/Jigyashu789/indian-legal-copilot/tar.gz/refs/heads/main"
ROOT = pathlib.Path("/tmp/indian-legal-copilot-main")
if not (ROOT / "src").exists():
    data = urllib.request.urlopen(URL, timeout=300).read()
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        try:
            tar.extractall("/tmp", filter="data")
        except TypeError:  # Python without extraction filters
            tar.extractall("/tmp")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "app")]

from gradio_app import demo  # noqa: E402

demo.launch()
