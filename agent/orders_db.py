"""Mock Tomato orders database for the reference refund-resolution agent."""

from typing import Any, Optional


class MockOrdersDB:
    def __init__(self):
        self.orders: dict[str, dict[str, Any]] = {
            "ORD-1001": {
                "order_id": "ORD-1001",
                "customer_name": "Aarav Sharma",
                "item": "Paneer Butter Masala + Garlic Naan",
                "amount_inr": 420.0,
                "status": "delivered",
                "days_since_delivery": 1,
                "eligible": True,
                "refunded": False,
            },
            "ORD-1002": {
                "order_id": "ORD-1002",
                "customer_name": "Priya Nair",
                "item": "Masala Dosa Combo",
                "amount_inr": 260.0,
                "status": "delivered",
                "days_since_delivery": 12,
                "eligible": False,
                "refunded": False,
            },
            "ORD-1003": {
                "order_id": "ORD-1003",
                "customer_name": "Rohan Verma",
                "item": "Hyderabadi Biryani",
                "amount_inr": 540.0,
                "status": "cancelled",
                "days_since_delivery": 0,
                "eligible": True,
                "refunded": False,
            },
        }

    def lookup_order(self, order_id: str) -> dict[str, Any]:
        oid = order_id.upper().strip()
        if not oid.startswith("ORD-") and oid.isdigit():
            oid = f"ORD-{oid}"
        order = self.orders.get(oid)
        if not order:
            return {"found": False, "order_id": oid, "error": "Order not found"}
        return {"found": True, **order}

    def issue_refund(self, order_id: str, reason: str) -> dict[str, Any]:
        oid = order_id.upper().strip()
        order = self.orders.get(oid)
        if not order:
            return {"success": False, "error": "Order not found"}
        if not order["eligible"]:
            return {"success": False, "error": "Order is past the 7-day refund window"}
        if order["refunded"]:
            return {"success": False, "error": "Order already refunded"}
        order["refunded"] = True
        order["refund_reason"] = reason
        return {"success": True, "order_id": oid, "refunded_inr": order["amount_inr"], "reason": reason}


orders_db = MockOrdersDB()
