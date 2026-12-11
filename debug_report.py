import traceback

from flask_login import login_user

from app import app
from models_db import Prediction, User

with app.app_context():
    users = User.query.all()

for user in users:
    with app.app_context():
        user = User.query.get(user.id)
        n = Prediction.query.filter_by(user_id=user.id).count()
        with app.test_request_context("/reports"):
            login_user(user)
            try:
                html = app.view_functions["reports_page"]()
                print(f"OK    {user.email}  ({n} predictions)")
            except Exception:
                print(f"\n===== FAILED for {user.email} ({n} predictions) =====\n")
                traceback.print_exc()
                print()