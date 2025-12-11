from PyQt5.QtWidgets import QApplication
from ui.main_ui import MainOCRUI
import sys

app = QApplication(sys.argv)

# Giao diện chính cho người dùng
main_win = MainOCRUI()
main_win.show()

# Giao diện test riêng
# test_win = TestUI()
# test_win.show()

sys.exit(app.exec_())
