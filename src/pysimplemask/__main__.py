# Copyright © UChicago Argonne LLC
# See LICENSE file for details
"""``python -m pysimplemask``: the ``pysimplemask`` command of this interpreter.

What an LLM client is configured to start (``python -m pysimplemask mcp``, see
``pysimplemask mcp config``): the interpreter by its full path finds the
package whatever the client's PATH is.
"""

import sys

from pysimplemask.cli import main

if __name__ == "__main__":
    sys.exit(main())
