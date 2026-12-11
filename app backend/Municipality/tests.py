import json
import io
from unittest.mock import patch

from PIL import Image
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase

from AdminAuth.models import AdminUser
from Authentication.models import Citizen
from Authentication.views import issue_token
from Posts.models import Problem, ProblemStatusUpdate


class MunicipalPortalApiTests(TestCase):
    def setUp(self):
        self.staff = self.create_citizen(
            "officer@example.com",
            "Meera",
            "Officer",
            is_staff=True,
        )
        self.staff_headers = {"Authorization": f"Bearer {issue_token(self.staff)}"}
        self.citizen = self.create_citizen("citizen@example.com", "Aarav", "Sharma")
        self.citizen_headers = {"Authorization": f"Bearer {issue_token(self.citizen)}"}

    def create_citizen(self, email, first_name, last_name, **extra_fields):
        return Citizen.objects.create_user(
            email=email,
            password="StrongPass!2026",
            first_name=first_name,
            last_name=last_name,
            phone=f"+91987654{len(email):04d}",
            postal_pin="110001",
            **extra_fields,
        )

    def problem(self, **overrides):
        data = {
            "reported_by": self.citizen,
            "description": "A large pothole is causing traffic problems.",
            "category": "pothole",
            "latitude": "28.6139000",
            "longitude": "77.2090000",
            "area_postal_pin": "110001",
            "city": "New Delhi",
            "status": Problem.Status.REPORTED,
            "upvote_count": 0,
        }
        data.update(overrides)
        return Problem.objects.create(**data)

    def test_municipal_login_rejects_regular_citizen(self):
        response = self.client.post(
            "/api/municipal/auth/login/",
            data=json.dumps({"email": self.citizen.email, "password": "StrongPass!2026"}),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 403)

    def test_municipal_login_returns_token_for_staff(self):
        response = self.client.post(
            "/api/municipal/auth/login/",
            data=json.dumps({"email": self.staff.email, "password": "StrongPass!2026"}),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("token", response.json())
        self.assertEqual(response.json()["municipal_user"]["id"], self.staff.id)

    def test_municipal_login_accepts_django_admin_user(self):
        admin_user = AdminUser.objects.create_user(
            email="dhruv20aggarwal@gmail.com",
            password="@IAMDHRUV@",
            is_staff=True,
        )

        response = self.client.post(
            "/api/municipal/auth/login/",
            data=json.dumps({"email": admin_user.email, "password": "@IAMDHRUV@"}),
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertIn("token", payload)
        self.assertEqual(payload["municipal_user"]["email"], admin_user.email)
        self.assertEqual(payload["municipal_user"]["source"], "admin")
        self.assertTrue(Citizen.objects.get(email=admin_user.email).is_staff)

    def photo(self):
        buffer = io.BytesIO()
        Image.new("RGB", (10, 10), "black").save(buffer, format="JPEG")
        return SimpleUploadedFile(
            "road.jpg", buffer.getvalue(), content_type="image/jpeg")

    @patch("Municipality.views.analyze_problem_photo")
    def test_model_lab_can_preview_an_image_without_creating_a_problem_or_login(self, mocked_analysis):
        mocked_analysis.return_value = {
            "issue_type": "pothole",
            "suggested_category": "pothole",
            "confidence": 0.91,
            "detection_count": 2,
            "model_mode": "roboflow",
            "note": "Roboflow hosted model prediction.",
        }

        response = self.client.post(
            "/api/municipal/ai-preview/",
            data={"photo": self.photo()},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["analysis"]["issue_type"], "pothole")
        self.assertEqual(Problem.objects.count(), 0)

    def test_regular_citizen_cannot_access_municipal_dashboard(self):
        response = self.client.get("/api/municipal/dashboard/", headers=self.citizen_headers)

        self.assertEqual(response.status_code, 403)

    def test_dashboard_returns_chart_ready_summary_data(self):
        self.problem(upvote_count=6)
        self.problem(
            category="garbage",
            city="Mumbai",
            status=Problem.Status.SOLVED,
            upvote_count=3,
        )

        response = self.client.get("/api/municipal/dashboard/?days=7", headers=self.staff_headers)

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["summary"]["total_problem_count"], 2)
        self.assertEqual(payload["summary"]["solved_problem_count"], 1)
        self.assertEqual(payload["summary"]["total_upvotes"], 9)
        self.assertEqual(len(payload["activity_trend"]), 7)
        self.assertEqual(payload["category_breakdown"][0]["category"], "garbage")

    def test_staff_can_assign_solve_and_create_status_history(self):
        problem = self.problem()

        response = self.client.patch(
            f"/api/municipal/problems/{problem.id}/",
            data=json.dumps(
                {
                    "status": "solved",
                    "assigned_to_id": self.staff.id,
                    "municipal_note": "Road repair was completed today.",
                }
            ),
            content_type="application/json",
            headers=self.staff_headers,
        )

        self.assertEqual(response.status_code, 200)
        problem.refresh_from_db()
        self.assertEqual(problem.status, Problem.Status.SOLVED)
        self.assertEqual(problem.assigned_to, self.staff)
        self.assertIsNotNone(problem.resolved_at)
        history = ProblemStatusUpdate.objects.get(problem=problem)
        self.assertEqual(history.updated_by, self.staff)
        self.assertEqual(history.note, "Road repair was completed today.")

    def test_map_markers_accept_status_filter(self):
        reported = self.problem()
        self.problem(status=Problem.Status.SOLVED, latitude="28.6140000")

        response = self.client.get("/api/municipal/map/markers/?status=reported", headers=self.staff_headers)

        self.assertEqual(response.status_code, 200)
        self.assertEqual([item["id"] for item in response.json()["markers"]], [reported.id])
