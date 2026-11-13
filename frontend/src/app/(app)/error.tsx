"use client";

import { RotateCcw, TriangleAlert } from "lucide-react";
import { useEffect } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";

/**
 * Error boundary for every page inside the app shell. Without it, an exception in any page falls through to
 * Next's root error screen, whose "Reload"/"Back" buttons reload the whole document (losing the selected
 * study, conversation and analysis state). Here the shell, session and sidebar stay mounted and "Try again"
 * re-renders only the failed page.
 */
export default function AppError({ error, retry }: { error: unknown; retry: () => void }) {
  useEffect(() => {
    console.error(error);
  }, [error]);
  const message = error instanceof Error ? error.message : String(error);
  return (
    <Card className="mx-auto mt-10 max-w-xl">
      <CardContent className="space-y-3 py-2">
        <div className="flex items-center gap-2 font-medium">
          <TriangleAlert className="size-5 text-st-urgent" /> This view hit an unexpected error
        </div>
        <p className="text-sm text-muted-foreground">
          Your session and data are unaffected. Try again to re-render this view; if the problem persists, open the
          item again from the sidebar.
        </p>
        <pre className="max-h-32 overflow-auto rounded-md bg-muted px-3 py-2 font-mono text-xs whitespace-pre-wrap">{message}</pre>
        <Button onClick={() => retry()}>
          <RotateCcw /> Try again
        </Button>
      </CardContent>
    </Card>
  );
}
